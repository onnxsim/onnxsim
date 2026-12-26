"""Run onnxsim over the models that PINTO_model_zoo publishes.

    git clone --depth 1 https://github.com/PINTO0309/PINTO_model_zoo zoo
    python pinto_sweep.py run zoo --max-mb 300 --out results.jsonl
    python pinto_sweep.py report results.jsonl

For every folder of the zoo, this downloads its smallest archive (with
``--all-archives``, each of them), if that is no larger than ``--max-mb``, and
keeps only the ONNX files. Of those it takes up to ``--models`` whose graphs
differ, as most are one graph at many resolutions.
``--sizes`` takes each graph twice, with its smallest and its largest inputs.
Each must give the same outputs in ONNX Runtime before and after
``onnxsim.simplify()``; "rounding" stands for a difference no larger than what
ONNX Runtime's own optimizer makes. With ``--slim``, onnxslim is run the same way.

For the largest archives, ``--read-mb`` takes the first graphs that differ and stops
the download there, rather than picking from all of them.

One line of JSON is written per archive, and the download is deleted. Those
that are in the output already are skipped, so an interrupted run goes on where
it stopped. The archives are served at their author's expense: ask before
running this on a schedule.
"""

import argparse
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARCHIVE = re.compile(
    r"https://s3[^\s\"']+?/pinto-model-zoo/([^/\s]+)/[^\s\"']+?\.tar\.gz"
)
MARK = "@@"
# What the weights next to a model are called.
DATA = (".onnx.data", ".onnx_data")

# --- Run in a child process, as a model may crash it or use up the memory -----


def _limit_memory(gigabytes):
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (gigabytes << 30, gigabytes << 30))


def _session(model, optimize=True):
    import onnxruntime as ort

    ort.set_default_logger_severity(4)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 4
    if not optimize:
        level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.graph_optimization_level = level
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def _random_feeds(session, fill):
    """Inputs with ``fill`` for each dynamic size that has no better guess.

    ``fill`` is a height and a width, the width being for the last axis.
    """
    import numpy as np

    height, width = fill
    rng = np.random.default_rng(0)
    types = {"float": "f4", "double": "f8", "float16": "f2", "bool": "?"}
    feeds = {}
    for i in session.get_inputs():
        shape = []
        for axis, dim in enumerate(i.shape):
            if isinstance(dim, int) and dim > 0:
                shape.append(dim)
            elif axis == 0 and len(i.shape) > 1:
                shape.append(1)
            elif axis == 1 and len(i.shape) == 4:
                shape.append(3)
            else:
                shape.append(width if axis == len(i.shape) - 1 else height)
        kind = i.type[len("tensor(") : -1]
        scale = 255 if kind == "uint8" else 1
        value = np.asarray(rng.random(shape) * scale)
        feeds[i.name] = value.astype(types.get(kind, kind))
    return feeds


def _graph(path):
    """What tells graphs apart: how often each operator occurs."""
    import onnx

    try:
        model = onnx.load(path, load_external_data=False)
    except Exception:  # noqa: BLE001 - reported when the model is run
        return str(path)
    return json.dumps(sorted(Counter(n.op_type for n in model.graph.node).items()))


def _input_size(path):
    """How many elements the inputs have, counting a dynamic size as 1."""
    import math

    import onnx

    try:
        graph = onnx.load(path, load_external_data=False).graph
    except Exception:  # noqa: BLE001 - reported when the model is run
        return 0
    weights = {i.name for i in graph.initializer}
    return sum(
        math.prod(max(d.dim_value, 1) for d in i.type.tensor_type.shape.dim)
        for i in graph.input
        if i.name not in weights
    )


def _data(path):
    """The files with weights that a model refers to."""
    import onnx
    from onnx.external_data_helper import ExternalDataInfo, uses_external_data

    try:
        graph = onnx.load(path, load_external_data=False).graph
    except Exception:  # noqa: BLE001 - reported when the model is run
        return set()
    return {
        Path(path).with_name(ExternalDataInfo(t).location)
        for t in graph.initializer
        if uses_external_data(t)
    }


def _missing_data(path):
    return {f for f in _data(path) if not f.exists()}


class _Input:
    """Standard input, counting what is read."""

    size = 0

    def read(self, n=-1):
        data = sys.stdin.buffer.read(n)
        self.size += len(data)
        return data


def _is_model(member):
    name = Path(member.name).name
    return member.isfile() and name.endswith(".onnx") and not name.startswith("._")


def _child_stream(folder, count, megabytes):
    """Unpack an archive from stdin until ``count`` distinct graphs are found."""
    source = _Input()
    result = {"files": 0, "picked": [], "complete": False}
    seen = set()
    try:
        with tarfile.open(fileobj=source, mode="r|gz") as archive:
            for member in archive:
                if source.size > megabytes * 1e6:
                    break
                if len(seen) == count and not any(map(_missing_data, result["picked"])):
                    break
                if member.name.endswith(DATA) and member.isfile():
                    archive.extract(member, folder, filter="data")
                    continue
                if len(seen) == count or not _is_model(member):
                    continue
                result["files"] += 1
                archive.extract(member, folder, filter="data")
                path = Path(folder, member.name)
                graph = _graph(path)
                if graph in seen:
                    path.unlink()
                else:
                    seen.add(graph)
                    result["picked"].append(str(path))
            else:
                result["complete"] = True
    except Exception as e:  # noqa: BLE001
        result["error"] = f"{type(e).__name__}: {e}"[:300]
    result["graphs"] = len(seen)
    result["read_mb"] = round(source.size / 1e6)
    return result


def _child_ends(folder):
    """Unpack from stdin each distinct graph with its smallest and largest inputs.

    Others are deleted at once, as a whole archive may not fit on the disk.
    """
    source = _Input()
    result = {"files": 0, "complete": False}
    kept = {}  # The smallest and the largest (input size, file size, path) of a graph.
    data = {}  # The files with weights of each of those.
    unwanted = set()  # The weights of deleted models, which may come after those.
    try:
        with tarfile.open(fileobj=source, mode="r|gz") as archive:
            for member in archive:
                path = Path(folder, member.name)
                if member.name.endswith(DATA) and member.isfile():
                    if path not in unwanted:
                        archive.extract(member, folder, filter="data")
                    continue
                if not _is_model(member):
                    continue
                result["files"] += 1
                archive.extract(member, folder, filter="data")
                model = (_input_size(path), path.stat().st_size, str(path))
                data[model] = _data(path)
                graph = _graph(path)
                same = {model, *kept.get(graph, ())}
                kept[graph] = (min(same), max(same))
                gone = same - {*kept[graph]}
                for other in gone:
                    unwanted |= data.pop(other)
                    Path(other[2]).unlink()
                used = {file for files in data.values() for file in files}
                unwanted -= used
                for file in unwanted:
                    file.unlink(missing_ok=True)
        result["complete"] = True
    except Exception as e:  # noqa: BLE001
        result["error"] = f"{type(e).__name__}: {e}"[:300]
    result["graphs"] = len(kept)
    result["picked"] = [m[2] for k in kept.values() for m in dict.fromkeys(k)]
    return result


def _child_list(folder, count, sizes):
    """The smallest file of each of the first ``count`` distinct graphs.

    With ``sizes``, those with the smallest and the largest inputs. A ``count``
    of 0 is no limit.
    """
    files = [p for p in Path(folder).rglob("*.onnx") if not p.name.startswith("._")]
    files = [p for p in files if p.is_file() and not p.is_symlink()]
    graphs = {}
    for path in sorted(files, key=lambda p: (p.stat().st_size, str(p))):
        graphs.setdefault(_graph(path), []).append(str(path))
    picked = [paths[0] for paths in graphs.values()]
    # Spread over all sizes rather than only the smallest.
    if count and len(picked) > count:
        step = (len(picked) - 1) / max(count - 1, 1)
        chosen = [picked[round(k * step)] for k in range(count)]
    else:
        chosen = picked
    if sizes:
        same = {paths[0]: sorted(paths, key=_input_size) for paths in graphs.values()}
        chosen = [p for c in chosen for p in dict.fromkeys((same[c][0], same[c][-1]))]
    return {"files": len(files), "graphs": len(picked), "picked": chosen}


def _child_original(path, tmp):
    import numpy as np
    import onnx

    _limit_memory(9)
    result = {"ok": False}
    try:
        model = onnx.load(path)
        result["nodes"] = len(model.graph.node)
        result["ops"] = sum(n.op_type != "Constant" for n in model.graph.node)
        result["producer"] = f"{model.producer_name} {model.producer_version}"
        session = _session(path)
        error = None
        # Some models only take the size they were exported for, and may crash
        # with a small one, so 480x640 comes before those.
        square = [(n, n) for n in (64, 8, 1, 128, 224, 320, 512, 640)]
        for fill in ((256, 256), (480, 640), *square):
            feeds = _random_feeds(session, fill)
            try:
                outputs = session.run(None, feeds)
                break
            except Exception as e:  # noqa: BLE001
                error = error or e
        else:
            raise error
        np.savez(f"{tmp}.in.npz", *feeds.values())
        np.savez(f"{tmp}.out.npz", *[np.asarray(o) for o in outputs])
        Path(f"{tmp}.names").write_text(json.dumps(list(feeds)))
        result["ok"] = True
    except Exception as e:  # noqa: BLE001
        result["error"] = f"{type(e).__name__}: {e}"[:400]
    return result


def _difference(a, b):
    """The share of the elements that differ, or 2 if the type or shape does."""
    import numpy as np

    a = np.asarray(a)
    if a.shape != b.shape or a.dtype != b.dtype:
        return 2
    if a.dtype.kind not in "fiub" or a.size == 0:
        return 0
    return float(1 - np.isclose(a, b, rtol=1e-2, atol=1e-3, equal_nan=True).mean())


def _child_simplify(path, tool, tmp):
    import resource

    import onnx

    _limit_memory(11)
    result = {"status": "error"}
    try:
        model = onnx.load(path)
        if tool == "onnxslim":
            import onnxslim

            start = time.time()
            simplified = onnxslim.slim(model)
        else:
            import onnxsim

            start = time.time()
            simplified, _ = onnxsim.simplify(model)
        result["seconds"] = round(time.time() - start, 2)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["peak_mb"] = round(peak / 1000)
        ops = Counter(n.op_type for n in simplified.graph.node)
        ops.pop("Constant", None)
        result["ops"] = sum(ops.values())
        result["histogram"] = dict(ops)

        large = simplified.ByteSize() >= 2**31 - 2**20
        onnx.save(
            simplified,
            f"{tmp}.sim.onnx",
            save_as_external_data=large,
            location=f"{Path(tmp).name}.sim.onnx.data",
        )
        result["status"] = "saved"
    except Exception as e:  # noqa: BLE001
        result["error"] = f"{type(e).__name__}: {e}"[:400]
    return result


def _child_check(path, tmp):
    """Run what ``_child_simplify`` saved, without the memory that one took."""
    import numpy as np

    _limit_memory(11)
    result = {"status": "error"}
    try:
        names = json.loads(Path(f"{tmp}.names").read_text())
        saved = np.load(f"{tmp}.in.npz")
        feeds = {n: saved[f"arr_{i}"] for i, n in enumerate(names)}
        session = _session(f"{tmp}.sim.onnx")
        outputs = session.run(None, feeds)
        saved = np.load(f"{tmp}.out.npz", allow_pickle=True)
        expected = [saved[k] for k in saved.files]

        difference = [_difference(a, b) for a, b in zip(outputs, expected)]
        if len(outputs) != len(expected) or max(difference, default=0) > 1:
            result["status"] = "mismatch"
        elif max(difference, default=0) == 0:
            result["status"] = "ok"
        else:
            # Rounding alone can pick another of two equal scores. That is so if
            # turning ONNX Runtime's own optimizer off changes as much, or if
            # there is no difference without it, as it may fuse other nodes.
            del session
            plain = _session(path, optimize=False).run(None, feeds)
            usual = [_difference(a, b) for a, b in zip(plain, expected)]
            result["difference"], result["usual"] = difference, usual
            harmless = all(a <= 2 * b for a, b in zip(difference, usual))
            if not harmless:
                session = _session(f"{tmp}.sim.onnx", optimize=False)
                outputs = session.run(None, feeds)
                exact = [_difference(a, b) for a, b in zip(outputs, plain)]
                result["unoptimized"] = exact
                harmless = not any(exact)
            result["status"] = "rounding" if harmless else "mismatch"
    except Exception as e:  # noqa: BLE001
        result["error"] = f"{type(e).__name__}: {e}"[:400]
    return result


def _simplify(path, tool, tmp):
    """Simplify a model and compare its outputs, returning both results."""
    result = _call("simplify", path, tool, tmp, timeout=200)
    if result["status"] == "saved":
        result.update(_call("check", path, tmp, timeout=300))
    for left in Path(tmp).parent.glob(f"{Path(tmp).name}.sim.onnx*"):
        left.unlink()
    return result


def _call(function, *args, timeout, stdin=None):
    """Run one of the ``_child_*`` functions, returning its result as a dict."""
    command = [sys.executable, "-I", __file__, "child", function, *map(str, args)]
    try:
        run = subprocess.run(
            command, capture_output=True, timeout=timeout, cwd="/", stdin=stdin
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "error": f"over {timeout} s"}
    for line in reversed(run.stdout.decode(errors="replace").splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK) :])
    return {"status": "crash", "error": f"exit code {run.returncode}"}


# --- Choosing and running archives --------------------------------------------


def _archives(zoo):
    """The URLs of the archives of each folder."""
    folders = {}
    for script in sorted(Path(zoo).rglob("*.sh")):
        for match in ARCHIVE.finditer(script.read_text(errors="replace")):
            folders.setdefault(match.group(1), set()).add(match.group(0))
    return folders


def _size(url):
    request = urllib.request.Request(url, method="HEAD")
    for _ in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return int(response.headers["Content-Length"])
        except urllib.error.HTTPError:
            return None
        except OSError:
            time.sleep(2)
    return None


def _run_folder(folder, url, size, args, gate):
    result = {"folder": folder, "url": url, "mb": round(size / 1e6), "models": []}
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        if args.read_mb or (args.sizes and not args.models):
            curl = subprocess.Popen(
                ["curl", "-sSfL", "--retry", "3", "-m", "7200", url],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            if args.read_mb:
                child = ("stream", tmp, args.models, args.read_mb)
            else:
                child = ("ends", tmp)
            listing = _call(*child, timeout=7200, stdin=curl.stdout)
            curl.kill()
            curl.wait()
            result["complete"] = listing.get("complete")
            result["read_mb"] = listing.get("read_mb")
            if "error" in listing:
                result["error"] = listing["error"]
        else:
            fetch = 'curl -sSfL --retry 3 -m 3600 "$1" | tar xz -C "$2" --no-same-owner --wildcards "*.onnx" "*.onnx?data"'
            done = subprocess.run(
                ["bash", "-o", "pipefail", "-c", fetch, "_", url, tmp],
                capture_output=True,
                text=True,
            )
            # A pattern without a match is no error, but a broken download is.
            harmless = ("Not found in archive", "previous errors")
            errors = [
                line
                for line in done.stderr.splitlines()
                if not any(text in line for text in harmless)
            ]
            if done.returncode and errors:
                result["error"] = "\n".join(errors)[-300:]
            with gate:
                listing = _call("list", tmp, args.models, int(args.sizes), timeout=1800)
        result["files"] = listing.get("files")
        result["graphs"] = listing.get("graphs")
        for path in listing.get("picked", []):
            model = {
                "file": str(Path(path).relative_to(tmp)),
                "mb": round(Path(path).stat().st_size / 1e6, 1),
            }
            with gate:
                model["original"] = _call("original", path, f"{tmp}/io", timeout=300)
            if model["original"].get("ok"):
                for tool in ("onnxsim", "onnxslim") if args.slim else ("onnxsim",):
                    with gate:
                        model[tool] = _simplify(path, tool, f"{tmp}/io")
            result["models"].append(model)
    # Says nothing about the models, so the archive is to be tried again.
    if "No space left on device" in json.dumps(result["models"]):
        result.setdefault("error", "No space left on device")
    return result


def run(args):
    skip = set(args.skip)
    finished = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            record = json.loads(line)
            if "error" not in record:
                finished.add(record["url" if args.all_archives else "folder"])
    folders = {
        folder: urls
        for folder, urls in _archives(args.zoo).items()
        if folder not in skip | finished and (not args.only or folder in args.only)
    }
    with ThreadPoolExecutor(16) as pool:
        urls = [(f, u) for f in folders for u in folders[f] if u not in finished]
        sizes = list(pool.map(lambda item: _size(item[1]), urls))
    order = sorted(
        (size, folder, url)
        for (folder, url), size in zip(urls, sizes)
        if size and size <= args.max_mb * 1e6
    )
    if not args.all_archives:
        smallest = {}
        for job in order:
            smallest.setdefault(job[1], job)
        order = list(smallest.values())
    print(
        f"{len(order)} archives, {sum(j[0] for j in order) / 1e9:.1f} GB "
        f"({len(folders) - len({j[1] for j in order})} folders have none "
        f"up to {args.max_mb} MB)",
        flush=True,
    )
    if args.dry_run:
        return 0
    if args.work:
        args.work.mkdir(parents=True, exist_ok=True)
    gate = threading.Semaphore(args.jobs)
    lock = threading.Lock()

    def job(item):
        size, folder, url = item
        try:
            result = _run_folder(folder, url, size, args, gate)
        except Exception as e:  # noqa: BLE001 - one folder must not stop the rest
            result = {"folder": folder, "url": url, "models": [], "error": repr(e)}
        with lock, args.out.open("a") as out:
            out.write(json.dumps(result) + "\n")

    with ThreadPoolExecutor(args.jobs + 1) as pool:
        list(pool.map(job, order))
    return report(args)


def report(args):
    records = {}
    for line in args.out.read_text().splitlines():
        record = json.loads(line)
        records[record["url"]] = record
    models = [(r["folder"], m) for r in records.values() for m in r["models"]]
    ran = [(f, m) for f, m in models if m["original"].get("ok")]
    print(
        f"{len(records)} archives of {len({r['folder'] for r in records.values()})} "
        f"folders, {sum(bool(r['models']) for r in records.values())} with ONNX"
    )
    print(f"{len(models)} models, {len(ran)} run as published")
    for record in records.values():
        if "error" in record:
            print("DOWNLOAD", record["url"], record["error"].strip()[-150:])
    failed = 0
    for tool in ("onnxsim", "onnxslim"):
        results = [(f, m, m[tool]) for f, m in ran if tool in m]
        if not results:
            continue
        status = Counter(r["status"] for _, _, r in results)
        seconds = sum(r.get("seconds", 0) for _, _, r in results)
        print(f"{tool}: {dict(status)}, {seconds:.0f} s")
        for folder, model, result in results:
            if result["status"] not in ("ok", "rounding"):
                failed += tool == "onnxsim"
                print(
                    "  ",
                    result["status"],
                    folder,
                    model["file"],
                    result.get("error", "")[:200],
                )
    for folder, model in ran:
        a, b = model.get("onnxsim", {}), model.get("onnxslim", {})
        if a.get("status") == b.get("status") == "ok" and a["ops"] > b["ops"]:
            x, y = Counter(a["histogram"]), Counter(b["histogram"])
            difference = {k: x[k] - y[k] for k in x | y if x[k] != y[k]}
            print(
                "LARGER THAN ONNXSLIM",
                a["ops"] - b["ops"],
                folder,
                model["file"],
                difference,
            )
    return 1 if failed else 0


def main():
    if sys.argv[1:2] == ["child"]:
        function, *arguments = sys.argv[2:]
        if function == "list":
            folder, count, sizes = arguments
            result = _child_list(folder, int(count), sizes == "1")
        elif function == "stream":
            folder, count, megabytes = arguments
            result = _child_stream(folder, int(count), float(megabytes))
        elif function == "ends":
            result = _child_ends(*arguments)
        elif function == "original":
            result = _child_original(*arguments)
        elif function == "check":
            result = _child_check(*arguments)
        else:
            result = _child_simplify(*arguments)
        print("\n" + MARK + json.dumps(result), flush=True)
        return 0

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("run", help="test the models, then report")
    p.add_argument("zoo", type=Path, help="a clone of PINTO_model_zoo")
    p.add_argument("--out", type=Path, default=Path("pinto_sweep.jsonl"))
    p.add_argument("--max-mb", type=float, default=300, help="largest archive")
    p.add_argument(
        "--all-archives", action="store_true", help="not only a folder's smallest"
    )
    p.add_argument(
        "--models", type=int, default=3, help="most graphs per folder; 0 for all"
    )
    p.add_argument(
        "--sizes",
        action="store_true",
        help="run each graph with its smallest and its largest inputs",
    )
    p.add_argument("--jobs", type=int, default=2, help="models at a time")
    p.add_argument(
        "--read-mb",
        type=float,
        help="stop reading an archive after this much, or once it gave --models graphs",
    )
    p.add_argument("--only", nargs="*", default=[], help="folders to run")
    p.add_argument("--skip", nargs="*", default=[], help="folders to leave out")
    p.add_argument("--slim", action="store_true", help="run onnxslim as well")
    p.add_argument("--work", type=Path, help="where to put the downloads")
    p.add_argument("--dry-run", action="store_true", help="only say what would run")
    p.set_defaults(function=run)
    p = commands.add_parser("report", help="summarize the results")
    p.add_argument("out", type=Path)
    p.set_defaults(function=report)
    args = parser.parse_args()
    if getattr(args, "sizes", False) and args.read_mb:
        parser.error("--sizes needs whole archives, without --read-mb")
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
