"""Print internal import dependencies between packages (evidence for coupling analysis)."""

import ast
from collections import defaultdict
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "holddemand"


def package_of(module: str) -> str:
    """Return the first package name under holddemand, for example 'ai'."""
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else "root"


def main() -> None:
    """Count imports from each package to each other package."""
    edges = defaultdict(set)
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC.parent).with_suffix("")
        mod = ".".join(rel.parts)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and \
                    node.module.startswith("holddemand"):
                src = path.parent.name if path.parent != SRC else path.stem
                dst = package_of(node.module)
                if node.module == "holddemand.domain":
                    dst = "domain"
                if src != dst:
                    edges[src].add((dst, mod))
    pkgs = sorted({p for p in edges} | {d for v in edges.values() for d, _ in v})
    print(f"{'package':<10} fan_out  depends on")
    for p in pkgs:
        deps = sorted({d for d, _ in edges.get(p, ())})
        print(f"{p:<10} {len(deps):<8} {', '.join(deps) or '-'}")
    print()
    print(f"{'package':<10} fan_in   used by")
    for p in pkgs:
        users = sorted({s for s, v in edges.items() if any(d == p for d, _ in v)})
        print(f"{p:<10} {len(users):<8} {', '.join(users) or '-'}")


if __name__ == "__main__":
    main()
