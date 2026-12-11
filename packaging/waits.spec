# PyInstaller spec for the Waits desktop app (Built by Dyber).
# Build with:  powershell -File build.ps1   (Windows)   or   ./build.sh   (Linux)
import os
import sys

WIN = sys.platform == "win32"

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

# transformers imports model code lazily by name, so PyInstaller can't see it.
# Bundle the core plus the architecture families Waits supports.
FAMILIES = ("auto", "llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "gemma3", "gpt2", "phi", "phi3",
            "olmo", "olmo2", "smollm3", "granite", "stablelm", "starcoder2", "gpt_neox", "falcon", "cohere")
SKIP = ("transformers.commands", "transformers.cli", "transformers.onnx", "transformers.kernels")


def keep(name):
    if name.startswith(SKIP):
        return False
    if name.startswith("transformers.models."):
        fam = name.split(".")[2]
        return fam in FAMILIES
    return True


hiddenimports = (
    collect_submodules("transformers", filter=keep)
    + collect_submodules("uvicorn")
    + collect_submodules("waits")
    + collect_submodules("anthropic")
    + (collect_submodules("winpty") + ["webview.platforms.edgechromium", "webview.platforms.winforms", "clr"]
       if WIN else [])
)

datas = [
    (os.path.join(ROOT, "waits", "static"), os.path.join("waits", "static")),
    (os.path.join(ROOT, "assets"), "assets"),
    (os.path.join(ROOT, "LICENSE"), "."),
    (os.path.join(ROOT, "LICENSING.md"), "."),
]
datas += collect_data_files("transformers", include_py_files=False)
binaries = []
if WIN:
    datas += collect_data_files("webview")
    # The Terminal panel's shell: pywinpty loads conpty.dll and runs OpenConsole.exe from its own folder, no hook.
    import winpty  # noqa: E402

    _WINPTY = os.path.dirname(winpty.__file__)
    binaries = [(os.path.join(_WINPTY, f), "winpty") for f in os.listdir(_WINPTY) if f.endswith((".dll", ".exe", ".pyd"))]
datas += collect_data_files("kernels")  # transformers 5 imports kernels, which reads python_depends.json at import
for pkg in ("transformers", "tokenizers", "safetensors", "huggingface_hub", "torch", "tqdm", "regex", "requests",
            "packaging", "filelock", "numpy", "pyyaml", "accelerate", "kernels", "fastapi", "uvicorn", "starlette", "pydantic", "pywinpty", "websockets", "anthropic", "httpx", "httpcore", "anyio", "distro", "jiter", "sniffio", "docstring_parser"):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

a = Analysis(
    [os.path.join(ROOT, "desktop.py")],
    pathex=[ROOT],
    datas=datas,
    binaries=binaries,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "jupyter", "notebook", "torchvision", "torchaudio",
              "tensorflow", "keras", "jax", "flax", "pandas", "scipy", "sklearn", "PIL.ImageQt", "PyQt5", "PySide6"]
             + ([] if WIN else ["webview", "winpty"]),
    module_collection_mode={"transformers": "pyz+py", "torch": "pyz+py"},
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="Waits",
    icon=os.path.join(ROOT, "assets", "waits.ico") if WIN else None,
    version=os.path.join(ROOT, "packaging", "version_info.txt") if WIN else None,
    console=not WIN,  # Linux: run from a terminal, which shows the address and quits on Ctrl+C
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Waits", upx=False)
