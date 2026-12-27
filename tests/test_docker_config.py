from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_dockerignore_excludes_secrets_and_venv() -> None:
    """Đảm bảo .dockerignore chặn tệp bí mật .env và môi trường ảo .venv."""
    dockerignore_path = PROJECT_ROOT / ".dockerignore"
    assert dockerignore_path.exists(), "Thiếu tệp .dockerignore ở thư mục gốc."

    ignored_entries = {
        line.strip()
        for line in dockerignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert ".env" in ignored_entries
    assert ".venv" in ignored_entries


def test_dockerfile_uses_multi_stage_non_root_and_layer_caching() -> None:
    """Kiểm tra Dockerfile tách multi-stage, cài requirements trước src và chạy non-root."""
    dockerfile_path = PROJECT_ROOT / "Dockerfile"
    assert dockerfile_path.exists(), "Thiếu tệp Dockerfile ở thư mục gốc."

    content = dockerfile_path.read_text(encoding="utf-8")
    assert "AS builder" in content
    assert "AS runtime" in content
    assert "COPY --from=builder /opt/venv /opt/venv" in content
    assert "USER appuser" in content
    assert content.index("COPY requirements.txt") < content.index("COPY src/")


def test_docker_compose_orchestrates_api_and_ui_services() -> None:
    """Kiểm tra docker-compose.yml cấu hình đúng api, ui, API key, volumes và healthcheck."""
    compose_path = PROJECT_ROOT / "docker-compose.yml"
    assert compose_path.exists(), "Thiếu tệp docker-compose.yml ở thư mục gốc."

    compose_data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = compose_data.get("services", {})

    assert "api" in services
    assert "ui" in services
    assert "8000:8000" in services["api"]["ports"]
    assert "8501:8501" in services["ui"]["ports"]

    api_volumes = services["api"].get("volumes", [])
    assert any("/app/data/processed" in str(v) for v in api_volumes)
    assert any("/app/data/vector_db" in str(v) for v in api_volumes)
    assert any("/home/appuser/.cache/huggingface" in str(v) for v in api_volumes)

    ui_env = services["ui"].get("environment", [])
    assert any("BOOKSTORE_API_URL=http://api:8000" in str(item) for item in ui_env)
    assert any("BOOKSTORE_API_KEY=" in str(item) for item in ui_env)
    assert services["ui"]["depends_on"]["api"]["condition"] == "service_healthy"
    assert "healthcheck" in services["api"]
    assert "healthcheck" in services["ui"]

def test_render_blueprint_configures_api_and_ui() -> None:
    """Kiểm tra render.yaml cấu hình đúng 2 service tách biệt, cổng $PORT và secrets an toàn."""
    render_path = PROJECT_ROOT / "render.yaml"
    assert render_path.exists(), "Thiếu tệp render.yaml ở thư mục gốc."

    data = yaml.safe_load(render_path.read_text(encoding="utf-8"))
    services = {svc["name"]: svc for svc in data.get("services", [])}

    assert "bookstore-ai-api" in services
    assert "bookstore-ai-ui" in services

    api = services["bookstore-ai-api"]
    ui = services["bookstore-ai-ui"]

    assert api["runtime"] == "docker"
    assert ui["runtime"] == "docker"
    assert "${PORT:-8000}" in api["dockerCommand"]
    assert "${PORT:-8501}" in ui["dockerCommand"]
    assert api["healthCheckPath"] == "/health"
    assert ui["healthCheckPath"] == "/_stcore/health"

    api_env = {item["key"]: item for item in api["envVars"]}
    ui_env = {item["key"]: item for item in ui["envVars"]}

    assert api_env["GEMINI_API_KEY"].get("sync") is False
    assert api_env["BOOKSTORE_API_KEY"].get("generateValue") is True
    assert ui_env["BOOKSTORE_API_KEY"]["fromService"]["name"] == "bookstore-ai-api"
    assert ui_env["BOOKSTORE_API_KEY"]["fromService"]["envVarKey"] == "BOOKSTORE_API_KEY"
    assert ui_env["BOOKSTORE_API_URL"].get("sync") is False
