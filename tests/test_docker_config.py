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


def test_dockerfile_uses_non_root_user_and_layer_caching() -> None:
    """Kiểm tra Dockerfile cài requirements trước khi chép src và chạy bằng non-root user."""
    dockerfile_path = PROJECT_ROOT / "Dockerfile"
    assert dockerfile_path.exists(), "Thiếu tệp Dockerfile ở thư mục gốc."

    content = dockerfile_path.read_text(encoding="utf-8")
    assert "USER appuser" in content
    assert content.index("COPY requirements.txt") < content.index("COPY src/")


def test_docker_compose_orchestrates_api_and_ui_services() -> None:
    """Kiểm tra docker-compose.yml cấu hình đúng 2 dịch vụ api, ui và biến BOOKSTORE_API_URL."""
    compose_path = PROJECT_ROOT / "docker-compose.yml"
    assert compose_path.exists(), "Thiếu tệp docker-compose.yml ở thư mục gốc."

    compose_data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = compose_data.get("services", {})

    assert "api" in services
    assert "ui" in services
    assert "8000:8000" in services["api"]["ports"]
    assert "8501:8501" in services["ui"]["ports"]

    ui_env = services["ui"].get("environment", [])
    assert any("BOOKSTORE_API_URL=http://api:8000" in str(item) for item in ui_env)
    assert services["ui"]["depends_on"]["api"]["condition"] == "service_healthy"