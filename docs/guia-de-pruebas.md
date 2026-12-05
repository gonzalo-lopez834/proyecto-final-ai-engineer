# Guía de pruebas por terminal

Todos los comandos son de **PowerShell**, ejecutados desde la carpeta del proyecto. Cada sección es independiente: podés saltar a la que te interese.

## 0. Antes de empezar

- Docker Desktop abierto.
- Archivo `.env` con `GOOGLE_API_KEY`, `MODEL_NAME` y `EMBEDDING_MODEL` (opcionalmente OpenRouter y LangSmith). Se parte de `.env.example`.
- Entorno virtual activo para todo lo que no sea Docker, y la consola en UTF-8 para ver bien los acentos:

```powershell
.venv\Scripts\Activate.ps1
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
```

## 1. Tests automáticos

```powershell
pytest
```

Los tests de integración necesitan un Redis real y **se saltean solos** si no lo hay. Para correrlos:

```powershell
docker run -d --name tenant-redis -p 127.0.0.1:6379:6379 redis:8
pytest
```

Si el contenedor ya existe: `docker start tenant-redis`. Los tests no usan claves ni red: los modelos son falsos y guionados.

## 2. Levantar todo con Docker Compose

```powershell
docker compose up --build -d
```

Levanta Redis 8 y la API en `http://localhost:8765` (otro puerto con `API_PORT` en `.env`). El primer arranque indexa el corpus (unos 97 artículos); los siguientes lo detectan y no recalculan nada.

```powershell
curl.exe http://localhost:8765/health           # debe responder {"status":"ok"}
docker compose logs api --tail 20               # ver el log de la API
```

Documentación interactiva: http://localhost:8765/docs

## 3. Probar la API: una consulta

En PowerShell conviene `Invoke-RestMethod` y enviar el cuerpo como bytes UTF-8; con `curl` los acentos se pueden romper y la API responde "error parsing the body".

```powershell
function Send-Json($Uri, $Object) {
    $json = $Object | ConvertTo-Json -Depth 5
    Invoke-RestMethod -Method Post -Uri $Uri -ContentType "application/json; charset=utf-8" `
        -Body ([System.Text.Encoding]::UTF8.GetBytes($json))
}

$job = Send-Json http://localhost:8765/tasks @{ task = "¿Cuál es el plazo mínimo de un contrato de alquiler de vivienda hoy?" }
$job            # job_id y status PENDING: la API responde al instante
```

Consultar el estado hasta que termine (PENDING, RUNNING, WAITING_APPROVAL, DONE, REJECTED o FAILED):

```powershell
do {
    Start-Sleep 3
    $estado = Invoke-RestMethod "http://localhost:8765/tasks/$($job.job_id)"
    $estado.status
} while ($estado.status -in "PENDING", "RUNNING")
$estado.result
```

Qué mirar: la respuesta cita artículos entre corchetes (`[ccyc_locacion:1198]`), avisa si una norma está derogada o modificada y termina con el descargo legal.

## 4. Acción crítica con aprobación humana y reinicio

La tarea que pide "publicar" o "enviar" se pausa hasta que una persona aprueba:

```powershell
$contrato = [string](Get-Content data\samples\contrato_ejemplo_01.txt -Raw -Encoding UTF8)   # el [string] es necesario en PowerShell 5.1
$job = Send-Json http://localhost:8765/tasks @{
    task = "Revisá este contrato contra la normativa vigente y publicá el informe"
    contract_text = $contrato
}
do { Start-Sleep 5; $estado = Invoke-RestMethod "http://localhost:8765/tasks/$($job.job_id)"; $estado.status } `
    while ($estado.status -in "PENDING", "RUNNING")
```

Debe terminar en `WAITING_APPROVAL` (tarda uno o dos minutos). **Prueba de persistencia:** reiniciá la API antes de aprobar.

```powershell
docker compose restart api
Start-Sleep 8
(Invoke-RestMethod "http://localhost:8765/tasks/$($job.job_id)").status      # sigue en WAITING_APPROVAL
```

Aprobar (o rechazar con `$false`):

```powershell
Send-Json "http://localhost:8765/tasks/$($job.job_id)/approve" @{ approved = $true }
Start-Sleep 5
(Invoke-RestMethod "http://localhost:8765/tasks/$($job.job_id)").status      # DONE
Get-ChildItem outbox | Sort-Object LastWriteTime | Select-Object -Last 1     # el informe publicado
```

Si rechazás, el estado final es `REJECTED` y no aparece ningún archivo nuevo. Aprobar dos veces la misma tarea devuelve `409`.

## 5. Consulta fuera de alcance

```powershell
$job = Send-Json http://localhost:8765/tasks @{ task = "¿Cuál es la capital de Francia?" }
Start-Sleep 5
(Invoke-RestMethod "http://localhost:8765/tasks/$($job.job_id)").result
```

Responde con un rechazo fijo, sin llamar a ningún agente (en LangSmith se ve solo `supervisor` y `synthesizer`).

## 6. Sin la API: scripts directos

Necesitan Redis y el corpus indexado (`python scripts/ingest_corpus.py`, una vez; es idempotente).

```powershell
python scripts\ask.py "¿Puedo pedir un depósito de tres meses de alquiler?"
python scripts\review_contract.py data\samples\contrato_ejemplo_01.txt "Revisá este contrato"
python scripts\evaluate_retrieval.py            # compara vectorial, texto e híbrida sobre el set de oro
python scripts\export_graph.py                  # regenera docs\graph.mmd (sin claves)
```

`run_scenarios.py` corre los 7 escenarios de punta a punta y **sobrescribe** `docs\evidence\scenario_runs.md` con `job_id` nuevos: las capturas de LangSmith que ya están en `docs\evidence\traces` dejarían de coincidir. No lo ejecutes salvo que vayas a rehacer las capturas.

## 7. Servidor MCP

```powershell
python scripts\mcp_smoke.py
```

Arranca el servidor como proceso, lista las herramientas y llama a las dos (ajuste y búsqueda). Debe terminar con `exit code: 0` y mostrar `search_legal_corpus` y `calculate_rent_adjustment`. Para usarlo desde un cliente real, ver "Servidor MCP" en el README.

## 8. Ver las trazas en LangSmith

1. Entrar a https://smith.langchain.com y abrir el proyecto indicado en `LANGSMITH_PROJECT`.
2. Filtrar por metadata `job_id` con el id de la tarea.
3. Las tareas con aprobación aparecen como dos trazas con el mismo `job_id`: una hasta la pausa y otra al reanudar.

## 9. Apagar y limpiar

```powershell
docker compose down             # apaga, conserva el índice y los jobs
docker compose down -v          # apaga y borra los datos de Redis (el próximo arranque reindexa)
```

## 10. Problemas frecuentes

| Síntoma | Causa y solución |
|---------|------------------|
| `429 RESOURCE_EXHAUSTED` en el log o en la traza | Se agotó la cuota gratuita de Gemini. Si hay clave de OpenRouter, la corrida sigue con el respaldo; si no, el job termina en `FAILED` con el motivo. |
| Una llamada tarda mucho | Cada llamada a un modelo tiene un plazo total (`LLM_TIMEOUT_SECONDS`, 60 s por defecto); al vencer pasa al siguiente proveedor. |
| `Bind for 0.0.0.0:8765 failed` | Otro programa usa el puerto. Cambiá `API_PORT` en `.env`. |
| La API no arranca y el log dice que falta una variable | Falta una variable obligatoria del `.env`; la aplicación falla a propósito y lo dice. |
| Tests de integración "skipped" | No hay Redis en `localhost:6379`. Ver sección 1. |
