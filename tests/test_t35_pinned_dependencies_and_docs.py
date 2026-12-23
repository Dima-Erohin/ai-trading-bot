import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_pkg_specs(text: str, pkg_name: str):
    """Извлекает все упоминания пакета в формате pip/requirements (включая закомментированные опциональные строки)."""
    pattern = re.compile(
        rf'(?<![A-Za-z0-9_.-])({re.escape(pkg_name)})(\s*(?:==|>=|<=|~=|!=|>|<)\s*[^\s"#\'\\]+)?',
        re.IGNORECASE,
    )
    specs = []
    for line in text.splitlines():
        # Ищем строки pip install или спецификации пакетов в requirements / ENV
        stripped = line.strip()
        if not stripped:
            continue
        is_pip_line = "pip install" in stripped or stripped.startswith('"') or stripped.startswith("'")
        is_req_line = bool(re.match(rf"^#?\s*{re.escape(pkg_name)}\s*(?:==|>=|<=|~=|!=|>|<|$)", stripped, re.IGNORECASE))
        is_env_pkg = "MT5_PIP_SPECS" in stripped or f"{pkg_name}==" in stripped or f"{pkg_name}>=" in stripped
        if not (is_pip_line or is_req_line or is_env_pkg):
            continue
        for m in pattern.finditer(stripped):
            # Пропускаем описательные комментарии после '#'
            comment_idx = stripped.find("#", 1) if stripped.startswith("#") else stripped.find("#")
            if comment_idx != -1 and m.start() > comment_idx:
                continue
            specs.append((stripped, m.group(1), (m.group(2) or "").strip()))
    return specs


def test_mt5_and_rpyc_dependencies_are_pinned_exact():
    # 1. Dockerfile.trader обязан жёстко фиксировать mt5linux== и rpyc==
    dockerfile_trader = (REPO_ROOT / "Dockerfile.trader").read_text(encoding="utf-8")
    for pkg in ("mt5linux", "rpyc"):
        specs = _extract_pkg_specs(dockerfile_trader, pkg)
        assert specs, f"Package {pkg} must be specified in Dockerfile.trader"
        for line, _, op_ver in specs:
            assert op_ver.startswith("=="), f"Dockerfile.trader has unpinned {pkg}: {line}"
            assert not op_ver.startswith(">="), f"Dockerfile.trader uses floating >= for {pkg}: {line}"

    # 2. requirements*.txt обязаны фиксировать mt5linux, rpyc и MetaTrader5 через ==
    req_files = sorted(REPO_ROOT.glob("requirements*.txt"))
    assert req_files, "Expected at least requirements.txt"
    for req_file in req_files:
        text = req_file.read_text(encoding="utf-8")
        for pkg in ("mt5linux", "rpyc", "MetaTrader5"):
            specs = _extract_pkg_specs(text, pkg)
            if req_file.name == "requirements.txt":
                assert specs, f"requirements.txt must pin {pkg}"
            for line, _, op_ver in specs:
                assert op_ver.startswith("=="), f"{req_file.name} has unpinned {pkg}: {line}"

    # 3. docker/mt5-wine/Dockerfile и entrypoint.sh: никаких незакреплённых pip install mt5linux / rpyc / MetaTrader5
    mt5_dockerfile = (REPO_ROOT / "docker" / "mt5-wine" / "Dockerfile").read_text(encoding="utf-8")
    for pkg in ("mt5linux", "rpyc", "MetaTrader5"):
        assert re.search(rf"{pkg}==[0-9]+(?:\.[0-9]+)+", mt5_dockerfile), (
            f"docker/mt5-wine/Dockerfile must declare exact == pin for {pkg}"
        )

    entrypoint = (REPO_ROOT / "docker" / "mt5-wine" / "entrypoint.sh").read_text(encoding="utf-8")
    for line in entrypoint.splitlines():
        if "pip install" in line:
            for pkg in ("MetaTrader5", "rpyc", "mt5linux"):
                if re.search(rf"\b{pkg}\b", line):
                    assert re.search(rf"{pkg}==", line), (
                        f"docker/mt5-wine/entrypoint.sh installs {pkg} without exact == pin: {line}"
                    )


def test_risk_semantics_doc_exists_and_covers_all_key_sections():
    doc_path = REPO_ROOT / "docs" / "RISK_SEMANTICS.md"
    assert doc_path.is_file(), "docs/RISK_SEMANTICS.md must exist"
    content = doc_path.read_text(encoding="utf-8")

    required_terms = [
        "Balance",
        "Equity",
        "00:00 UTC",
        "Kill-Switch",
        "PENDING",
        "/resume",
        "/resume reset",
        "dual-demo",
        "ALLOW_LIVE_TRADING",
        "trade_mode",
    ]
    for term in required_terms:
        assert term in content, f"docs/RISK_SEMANTICS.md missing required section/term: {term}"

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/RISK_SEMANTICS.md" in readme, "README.md must link to docs/RISK_SEMANTICS.md"
