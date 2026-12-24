"""Add Jenkins build tracking: Jenkins -> API -> Postgres -> Grafana.
Run once from the project root: python add_dashboard.py
"""
import json
import re
from pathlib import Path

files = {}

def read(path):
    return Path(path).read_text(encoding="utf-8")

def sub(path, pattern, repl):
    text = files.get(path) or read(path)
    text, n = re.subn(pattern, lambda m: repl(m), text, count=1)
    if n != 1:
        raise SystemExit(f"Could not find the expected line in {path}. Nothing was changed.")
    files[path] = text

if "/builds" in read("platform/api/main.py"):
    raise SystemExit("Already applied. Nothing was changed.")

files["platform/api/main.py"] = read("platform/api/main.py").rstrip() + '''


class BuildResult(BaseModel):
    model: str
    build_number: int
    result: str
    duration_ms: int


@app.post("/builds")
def save_build(b: BuildResult):
    import psycopg

    with psycopg.connect(os.environ["DATABASE_URL"]) as db:
        db.execute("CREATE TABLE IF NOT EXISTS builds (time timestamptz DEFAULT now(), "
                   "model text, build_number int, result text, duration_ms int)")
        db.execute("INSERT INTO builds (model, build_number, result, duration_ms) "
                   "VALUES (%s, %s, %s, %s)",
                   (b.model, b.build_number, b.result, b.duration_ms))
    return {"saved": True}
'''

files["platform/api/requirements.txt"] = read("platform/api/requirements.txt").rstrip() + "\npsycopg[binary]\n"

sub("docker-compose.yml", r'( +)ports: \["8000:8000"\]',
    lambda m: f'{m[0]}\n{m[1]}environment:\n{m[1]}  DATABASE_URL: postgresql://mlops:mlops@postgres:5432/mlops\n{m[1]}depends_on: [postgres]')

sub("Jenkinsfile", r'always \{ echo "Result: \$\{currentBuild\.currentResult\}" \}(\s*//[^\n]*TODO[^\n]*)?',
    lambda m: '''always {
      echo "Result: ${currentBuild.currentResult}"
      sh """curl -sf -X POST http://api:8000/builds -H 'Content-Type: application/json' -d '{"model":"${params.MODEL}","build_number":${env.BUILD_NUMBER},"result":"${currentBuild.currentResult}","duration_ms":${currentBuild.duration}}' || echo 'Could not save build result'"""
    }''')

files["dashboards/provisioning/datasources/builds.yml"] = """apiVersion: 1
datasources:
  - name: Builds DB
    uid: builds-db
    type: postgres
    url: postgres:5432
    user: mlops
    jsonData:
      database: mlops
      sslmode: disable
    secureJsonData:
      password: mlops
"""

files["dashboards/provisioning/dashboards/builds.yml"] = """apiVersion: 1
providers:
  - name: builds
    type: file
    options:
      path: /etc/grafana/provisioning/dashboards
"""

ds = {"type": "postgres", "uid": "builds-db"}

def panel(i, title, kind, sql, x, y, w):
    return {"id": i, "title": title, "type": kind, "datasource": ds,
            "gridPos": {"x": x, "y": y, "w": w, "h": 8},
            "targets": [{"refId": "A", "datasource": ds, "rawQuery": True,
                         "format": "table", "rawSql": sql}]}

count = "SELECT count(*) FROM builds WHERE $__timeFilter(time) AND result = '{}'"
panels = [panel(i + 1, t, "stat", count.format(r), i * 8, 0, 8) for i, (t, r) in enumerate(
    [("Promoted", "SUCCESS"), ("Rejected by gate", "UNSTABLE"), ("Failed", "FAILURE")])]
panels.append(panel(4, "Latest builds", "table",
    "SELECT time, model, build_number, result, duration_ms / 1000.0 AS seconds "
    "FROM builds WHERE $__timeFilter(time) ORDER BY time DESC LIMIT 50", 0, 8, 24))

files["dashboards/provisioning/dashboards/builds.json"] = json.dumps(
    {"uid": "mlops-builds", "title": "MLOps builds", "schemaVersion": 39,
     "refresh": "30s", "time": {"from": "now-7d", "to": "now"}, "panels": panels}, indent=2)

for path, text in files.items():
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    print("updated", path)