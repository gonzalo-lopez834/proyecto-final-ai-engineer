# Tenant Copilot

Asistente de IA que revisa contratos de alquiler de vivienda contra la normativa argentina vigente. Combina RAG sobre fuentes oficiales, un grafo de agentes con supervisor, una API asíncrona con persistencia en Redis y trazabilidad con LangSmith.

> Es una herramienta de apoyo. **No reemplaza el asesoramiento de un abogado.** Cada informe lo aclara con un descargo que agrega el código, no el modelo.

## Qué hace

Recibe una tarea (por ejemplo "revisá este contrato") y, opcionalmente, el texto del contrato. Devuelve un informe cuyas afirmaciones legales citan el artículo exacto que las respalda, advierte cuando una norma está **derogada o modificada** y recalcula los montos con una herramienta en vez de "a ojo". Las consultas ajenas a alquileres se rechazan sin consultar a ningún modelo. Las acciones con efecto (publicar o enviar el informe) quedan en pausa hasta que una persona las aprueba.

## Levantarlo con un solo comando

Requisitos: Docker y una clave de Google AI Studio (Python 3.12 o superior solo si corrés sin Docker).

```bash
cp .env.example .env      # completá GOOGLE_API_KEY, MODEL_NAME y EMBEDDING_MODEL
docker compose up --build
```

Eso levanta Redis 8 y la API en `http://localhost:8765` (cambiable con `API_PORT`). **El primer arranque indexa el corpus** (97 artículos), que según la cuota de embeddings tarda desde unos segundos hasta un par de minutos; los siguientes arranques no recalculan nada mientras el corpus y la configuración de embeddings no cambien. Documentación interactiva en `/docs`.

Sin Docker para la API (Redis sí hace falta):

```bash
docker run -d --name tenant-redis -p 127.0.0.1:6379:6379 redis:8
python -m venv .venv && .venv/Scripts/activate        # en Linux/Mac: source .venv/bin/activate
pip install -e ".[dev]"
python scripts/ingest_corpus.py                        # una vez; es idempotente
uvicorn tenant_copilot.api.app:app --port 8765
```

### Uso de la API

```bash
# 1. Encolar una tarea (responde al instante con un job_id)
curl -X POST localhost:8765/tasks -H "Content-Type: application/json" \
  -d '{"task": "Revisá este contrato y publicá el informe", "contract_text": "CLÁUSULA PRIMERA..."}'

# 2. Consultar el estado: PENDING, RUNNING, WAITING_APPROVAL, DONE, REJECTED o FAILED
curl localhost:8765/tasks/<job_id>

# 3. Si quedó en WAITING_APPROVAL, una persona decide
curl -X POST localhost:8765/tasks/<job_id>/approve -H "Content-Type: application/json" \
  -d '{"approved": true}'
```

Los informes aprobados se escriben en `outbox/` (efecto simulado de "publicar"). En Windows, `curl` puede romper los acentos del cuerpo JSON: la [guía de pruebas](docs/guia-de-pruebas.md) usa PowerShell.

### Servidor MCP

Además de la API, el proyecto incluye un servidor [MCP](https://modelcontextprotocol.io) que expone las dos herramientas de los agentes, `search_legal_corpus` y `calculate_rent_adjustment`, a cualquier cliente compatible (por ejemplo Claude Desktop). Usa las mismas validaciones Pydantic que los agentes. Necesita Redis y las claves del `.env`, igual que la API. Está probado con un cliente JSON-RPC propio (`python scripts/mcp_smoke.py`) y con tests; no lo probé con Claude Desktop.

```bash
python -m tenant_copilot.mcp_server        # habla por stdio, lo lanza el cliente MCP
```

Configuración de ejemplo para el cliente (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "tenant-copilot": {
      "command": "C:/ruta/al/repo/.venv/Scripts/python.exe",
      "args": ["-m", "tenant_copilot.mcp_server"]
    }
  }
}
```

## Cómo funciona

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	researcher(researcher)
	analyst(analyst)
	synthesizer(synthesizer)
	gate(gate)
	approval(approval)
	publish(publish)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	analyst --> supervisor;
	approval -.-> __end__;
	approval -.-> publish;
	gate -.-> __end__;
	gate -.-> approval;
	researcher --> supervisor;
	supervisor -.-> analyst;
	supervisor -.-> researcher;
	supervisor -.-> synthesizer;
	synthesizer --> gate;
	publish --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

*(Generado desde el grafo compilado con `python scripts/export_graph.py`; está en `docs/graph.mmd`.)*

| Nodo | Rol |
|------|-----|
| `supervisor` | Decide quién actúa. El LLM propone y **reglas en código** (`graph/routing.py`) validan: tope de pasos, tope de reintentos por especialista y no se puede terminar sin investigación y análisis. También puede declarar una tarea fuera de alcance, pero solo en su primera decisión; el `synthesizer` responde entonces con un texto fijo, sin llamar a ningún modelo. |
| `researcher` | Busca artículos con la herramienta `search_legal_corpus` (RAG híbrido). No interpreta. |
| `analyst` | Compara el contrato con los artículos y recalcula montos con `calculate_rent_adjustment` (aritmética `Decimal` exacta). |
| `synthesizer` | Redacta el informe final. El código agrega el descargo legal y **verifica que cada id citado haya sido realmente recuperado**; si no, lo advierte en la respuesta. |
| `gate` → `approval` → `publish` | Si la tarea pide publicar o enviar (regla determinista, nunca el LLM), el grafo se pausa con `interrupt` hasta que una persona aprueba o rechaza. |

Los especialistas **no ven la conversación**: reciben solo su instrucción y el contexto que necesitan, lo que evita contaminación de contexto. El texto del contrato se trata como dato, nunca como instrucciones.

### RAG

- **Corpus** (`data/corpus/`): artículos del Código Civil y Comercial (arts. 1187–1226 de locación y 5 de contratos en general), DNU 70/2023 y Ley 27.551 (derogada por el DNU), más la guía "Ley simple" del Ministerio de Justicia. Cada fragmento es un artículo con metadatos: ley, artículo, sección, **estado** (`in_force`, `amended`, `repealed`), URL de origen y fecha de verificación. Ver `data/corpus/SOURCES.md` y el [ADR 0002](docs/adr/0002-corpus-de-fuentes-oficiales.md).
- **Recuperación híbrida:** búsqueda vectorial (embeddings, coseno) y búsqueda por palabras (BM25 con stemming en español) en paralelo sobre Redis, fusionadas con *Reciprocal Rank Fusion*. La consulta del usuario se reduce a tokens antes de armar la query de texto, para que no pueda inyectar sintaxis de búsqueda.
- **Respuestas con "No lo sé"** (`python scripts/ask.py "¿...?"`, módulo `rag/qa.py`; el grafo de agentes no pasa por acá): el LLM devuelve solo `can_answer`, `answer` y los ids que usó; **las citas las construye el sistema** desde los metadatos del fragmento recuperado, así que no se puede inventar una cita. Sin fuente válida, la respuesta es "No lo sé", y esta vía sí informa la fecha de corte del corpus.
- **Evaluación:** `data/eval/golden_set.json` (24 preguntas con artículos relevantes) y `python scripts/evaluate_retrieval.py` compara vectorial, texto e híbrida. Resultado medido con k=5:

  | Estrategia | Hit rate | Recall | Precisión | MRR |
  |------------|----------|--------|-----------|-----|
  | solo vectorial | 0,96 | 0,96 | 0,30 | 0,94 |
  | solo palabras | 0,79 | 0,73 | 0,23 | 0,73 |
  | híbrida (RRF) | 1,00 | 0,98 | 0,30 | 0,87 |

  La híbrida no deja ninguna pregunta sin un artículo relevante entre los 5 primeros, pero la vectorial sola ordena mejor el primer resultado (MRR). Ver limitaciones abajo.

### Persistencia y estado

- El *checkpointer* del grafo es `AsyncRedisSaver`: el `job_id` es el `thread_id`, así que una corrida pausada **sobrevive a un reinicio del servidor** (probado con un proceso nuevo, con un reinicio del contenedor de la API en Docker Compose y con un test de integración contra Redis real).
- El estado de cada job vive en Redis (con TTL de 24 h) como un modelo Pydantic validado; una entrada corrompida falla en voz alta en vez de filtrarse a la API.
- Una aprobación doble simultánea reanuda el grafo una sola vez (`HSETNX`): la segunda recibe `409`.
- Un job nunca queda colgado en `RUNNING`: cualquier excepción termina en `FAILED` con el motivo.

### Modelos y resiliencia

Gemini es el modelo principal; si falla se prueban, en este orden, Mistral (si está configurado) y OpenRouter. Los nombres de modelo y las claves vienen solo de variables de entorno; no hay ninguno escrito en el código. Los reintentos por defecto de los SDK retrasan el cambio de proveedor, por eso `LLM_MAX_RETRIES` vale 1 por defecto. Además, **cada llamada a un modelo tiene un plazo total** (`LLM_TIMEOUT_SECONDS`, reintentos incluidos): los timeouts de los SDK miden cada lectura de red, no la llamada entera, y un proveedor que va goteando bytes los esquiva (en una corrida real un respaldo tardó 420 s con un timeout de 60 s). Al vencer el plazo se pasa al siguiente proveedor.

### Observabilidad

LangSmith se activa con `LANGSMITH_TRACING=true` y `LANGSMITH_API_KEY`. Cada corrida queda etiquetada con `job_id` en la metadata. **Antes de salir de la máquina, todas las entradas y salidas pasan por un enmascarado** de emails, CUIT/CUIL, DNI (junto a una palabra clave), CBU y teléfonos (`observability/redaction.py`).

> `LANGSMITH_TRACING=true` como variable de entorno activaría además el trazado global de LangChain, que envía trazas **sin** enmascarar. Por eso, al arrancar, la aplicación elimina esas variables globales (`LANGSMITH_TRACING`, `LANGCHAIN_TRACING_V2` y equivalentes) y usa solo su propio tracer con enmascarado. Es necesario con Docker Compose, que exporta todo el `.env` como variables de entorno.

## Estructura

```
src/tenant_copilot/
  core/           configuración tipada (fail-fast) y pila de LLM con respaldos
  domain/         modelos Pydantic y reglas puras (sin I/O), incluido el cálculo de ajuste
  rag/            corpus, embeddings, índice Redis, recuperación híbrida, ingesta y QA con citas
  tools/          herramientas de los agentes, con esquemas de entrada y salida Pydantic
  agents/         investigador y analista (ReAct con contexto aislado)
  graph/          estado, supervisor, guardarraíles, aprobación humana y armado del grafo
  persistence/    cliente Redis y almacén de jobs
  observability/  enmascarado de datos personales y tracer de LangSmith
  api/            app FastAPI, esquemas, ejecución en segundo plano y cableado de producción
  mcp_server/     servidor MCP con la búsqueda legal y el cálculo de ajuste
scripts/          ingesta, evaluación, escenarios, diagrama y utilidades de línea de comandos
data/             corpus legal, set de evaluación y contrato de ejemplo (sintético)
docs/adr/         decisiones de arquitectura
```

Las decisiones de alcance y capas están en el [ADR 0001](docs/adr/0001-alcance-y-capas.md).

## Configuración

Todo sale de variables de entorno (o de `.env`). Falta una requerida y la aplicación **no arranca** con un mensaje claro.

| Variable | Obligatoria | Para qué |
|----------|-------------|----------|
| `GOOGLE_API_KEY`, `MODEL_NAME`, `EMBEDDING_MODEL` | sí | LLM principal y embeddings |
| `EMBEDDING_DIMENSIONS` | no (1536) | Tamaño de los vectores; cambiarlo obliga a reindexar |
| `OPENROUTER_API_KEY` + `OPENROUTER_MODEL_NAME` | no | Respaldo gratuito |
| `MISTRAL_API_KEY` + `MISTRAL_MODEL_NAME` | no | Respaldo adicional |
| `LLM_MAX_RETRIES`, `LLM_TIMEOUT_SECONDS` | no (1 y 60) | Reintentos y plazo total (segundos) por llamada antes de pasar al respaldo |
| `REDIS_URL` | no | Redis para índice, jobs y checkpoints |
| `RAG_INDEX_NAME`, `CORPUS_DIR`, `INGEST_ON_STARTUP` | no | Índice y corpus |
| `MAX_SUPERVISOR_STEPS`, `MAX_VISITS_PER_AGENT`, `RECURSION_LIMIT` | no (6, 2, 30) | Topes anti-bucle del supervisor |
| `OUTBOX_DIR` | no | Dónde se "publican" los informes aprobados |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | no | Trazas |

## Tests y evidencia

Guía paso a paso para probar todo desde la terminal (PowerShell): [`docs/guia-de-pruebas.md`](docs/guia-de-pruebas.md).

```bash
pytest                       # los tests de integración se saltean solos si no hay Redis
python scripts/run_scenarios.py   # corre los escenarios por el runtime real y escribe la evidencia
```

La suite usa LLM falsos guionados (sin red ni claves) y, donde importa, un Redis real. `scripts/run_scenarios.py` ejecuta siete escenarios de punta a punta y deja el resultado, con el `job_id` de cada corrida para encontrarla en LangSmith, en [`docs/evidence/scenario_runs.md`](docs/evidence/scenario_runs.md).

### Trazas en LangSmith

Capturas de la corrida de [`scenario_runs.md`](docs/evidence/scenario_runs.md), en `docs/evidence/traces/`:

| Captura | Qué muestra |
|---------|-------------|
| `01a-…`, `01b-…` | Revisión completa: supervisor, dos rondas de investigador y analista (el supervisor devolvió el trabajo al ver cláusulas sin verificar), sintetizador y `gate`; y la herramienta `search_legal_corpus` |
| `02-calculo-ajuste.png` | El analista usa `calculate_rent_adjustment` (0,00 s, sin modelo) |
| `03-fallback-gemini-429.png` | Gemini responde `429 RESOURCE_EXHAUSTED` y la corrida continúa con OpenRouter |
| `04a-…`, `04b-…` | Acción crítica aprobada: pausa en `approval` (primera traza) y reanudación hasta `publish` (segunda traza, mismo `job_id`) |
| `05-fuera-de-alcance.png` | Consulta ajena: solo `supervisor` y `synthesizer`, sin llamar a ningún agente |
| `06-accion-rechazada.png` | Acción crítica rechazada: la reanudación termina en `approval` sin `publish` |

> En esa corrida, el escenario 3 tardó 450 s: en LangSmith se ve que Gemini respondió 429 y el respaldo gratuito de OpenRouter tardó 420 s en una sola llamada. El escenario 7 tardó 877 s y no inspeccioné su traza, así que no sé si fue la misma causa. El caso 3 motivó el plazo total por llamada descripto en "Modelos y resiliencia"; las trazas son anteriores a ese arreglo.

## Limitaciones conocidas

- **Vigencia legal:** el corpus tiene fecha de corte y la normativa cambia. Hay un proyecto de ley en trámite que no está incorporado. Verificar siempre contra la fuente oficial.
- **Evaluación acotada:** el set de evaluación tiene 24 preguntas, escritas por el autor del proyecto tras leer el corpus; sirve para detectar regresiones, no para afirmar calidad general. Hay una brecha de vocabulario conocida ("rescindir" frente a "resolución anticipada").
- **Enmascarado de datos personales:** son patrones de identificadores argentinos conocidos; **no detecta nombres de personas ni domicilios** en texto libre.
- **Fecha de corte:** las respuestas de `scripts/ask.py` informan la fecha de corte del corpus, pero el informe del grafo todavía no la muestra: su descargo habla de "la fecha de corte indicada" sin escribirla.
- **Citas:** el sistema verifica que cada id citado se haya recuperado, pero no que el artículo respalde semánticamente la afirmación. Eso lo revisa una persona.
- **Sin autenticación:** la API no tiene login ni límite de uso, y Redis no tiene contraseña. Está pensada para correr en tu máquina: el compose publica la API solo en `127.0.0.1` y no publica Redis. Para exponerla hay que poner autenticación y límite de tasa delante.
- **Modelos gratuitos:** los planes gratuitos tienen límites de cuota y sus términos de uso de datos varían; no cargues contratos reales sin revisarlos.
- **Ajuste de alquiler:** el módulo solo hace la matemática; qué índice y qué periodicidad corresponden lo deciden el contrato y la normativa, no el código.
