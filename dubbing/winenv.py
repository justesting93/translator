"""Windows: make pip-installed NVIDIA DLLs visible before faster-whisper / ctranslate2 is imported."""
import glob
import os
import site
import sys

_done = False


def prepare_cuda_dlls() -> list[str]:
    global _done
    if _done or os.name != "nt":
        return []
    _done = True
    roots = list(site.getsitepackages())
    user_site = site.getusersitepackages()
    if isinstance(user_site, str):
        roots.append(user_site)
    roots.append(os.path.join(sys.prefix, "Lib", "site-packages"))

    added = []
    for root in dict.fromkeys(roots):
        for bin_dir in glob.glob(os.path.join(root, "nvidia", "*", "bin")):
            if bin_dir in added or not os.path.isdir(bin_dir):
                continue
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(bin_dir)
            except (OSError, AttributeError):
                pass
            added.append(bin_dir)
    return added
