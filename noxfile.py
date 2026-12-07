from nox import Session, options, param, parametrize
from nox_uv import session

options.error_on_external_run = True
options.default_venv_backend = "uv"
options.sessions = ["lint", "type_check", "test", "docs"]


@session(
    python=["3.11", "3.12", "3.13", "3.14", "3.14t", "3.15", "3.15t"],
    uv_groups=["test"],
    reuse_venv=True,
)
def test(s: Session) -> None:
    s.run(
        "pytest",
        "--cov=fact",
        "--cov-report=html",
        "--cov-report=term",
        "--cov-fail-under=100",
        "tests",
        *s.posargs,
    )


@session(uv_only_groups=["lint"], reuse_venv=True)
@parametrize(
    "command",
    [
        param(
            [
                "ruff",
                "check",
                ".",
                "--select",
                "I",
                # Also remove unused imports.
                "--select",
                "F401",
                "--extend-fixable",
                "F401",
                "--fix",
            ],
            id="sort_imports",
        ),
        param(["ruff", "format", "."], id="format"),
        param(["rumdl", "fmt", "."], id="md_format"),
    ],
)
def fmt(s: Session, command: list[str]) -> None:
    s.run(*command)


@session(uv_only_groups=["lint"], reuse_venv=True)
@parametrize(
    "command",
    [
        param(["ruff", "check", "."], id="lint_check"),
        param(["ruff", "format", "--check", "."], id="format_check"),
        param(["rumdl", "check", "."], id="md_format_check"),
    ],
)
def lint(s: Session, command: list[str]) -> None:
    s.run(*command)


@session(uv_only_groups=["lint"], reuse_venv=True)
def lint_fix(s: Session) -> None:
    s.run("ruff", "check", ".", "--extend-fixable", "F401", "--fix")


@session(uv_groups=["type_check", "test", "nox"], reuse_venv=True)
def type_check(s: Session) -> None:
    s.run("mypy", "src", "tests", "noxfile.py")


# Environment variable needed for mkdocstrings-python to locate source files.
doc_env = {
    "PYTHONPATH": "src",
    # Silence warning about unreleased MkDocs 2:
    #   https://github.com/squidfunk/mkdocs-material/pull/8564
    "NO_MKDOCS_2_WARNING": str(1),
}


@session(uv_only_groups=["docs"], reuse_venv=True)
def docs(s: Session) -> None:
    s.run("mkdocs", "build", env=doc_env)


@session(uv_only_groups=["docs"], reuse_venv=True)
def docs_check_urls(s: Session) -> None:
    s.run("mkdocs", "build", env=doc_env | {"HTMLPROOFER_VALIDATE_EXTERNAL_URLS": str(True)})


@session(uv_only_groups=["docs"], reuse_venv=True)
def docs_offline(s: Session) -> None:
    s.run("mkdocs", "build", env=doc_env | {"MKDOCS_MATERIAL_OFFLINE": str(True)})


@session(uv_only_groups=["docs"], reuse_venv=True)
def docs_serve(s: Session) -> None:
    s.run("mkdocs", "serve", env=doc_env)


@session(uv_only_groups=["docs"], reuse_venv=True)
def docs_github_pages(s: Session) -> None:
    s.run("mkdocs", "gh-deploy", "--force", env=doc_env)


@session(uv_groups=["licenses"], reuse_venv=True, uv_no_install_project=True)
def licenses(s: Session) -> None:
    s.run(
        "pip-licenses",
        "--format=markdown",
        "--output-file=./docs/licenses/summary.txt",
        *s.posargs,
    )
    s.run(
        "pip-licenses",
        "--format=plain-vertical",
        "--with-license-files",
        "--no-license-path",
        "--output-file=./docs/licenses/license_files.txt",
    )
    s.run("pip-licenses", *s.posargs)
    s.run("pip-licenses", "--summary")
