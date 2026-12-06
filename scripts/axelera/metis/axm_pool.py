"""Relabel a memory pool of a compiled .axm: axm_pool.py IN OUT POOL MEMORY (e.g. l2_constant ddr)."""
import json, sys, zipfile
src, dst, pool, mem = sys.argv[1:5]
with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zo:
    for info in zi.infolist():
        data = zi.read(info)
        if info.filename == "model.json":
            m = json.loads(data)
            for p in m["memory_pools"]:
                if p["name"] == pool:
                    print(f"{pool}: {p['memory']} -> {mem} ({p['size']} B)")
                    p["memory"] = mem
            data = json.dumps(m, indent=4).encode()
        zo.writestr(info, data)
