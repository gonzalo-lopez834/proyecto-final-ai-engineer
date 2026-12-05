# Tenant Copilot

Asistente de IA que revisa contratos de alquiler contra la normativa argentina vigente. Combina RAG sobre fuentes oficiales, un grafo de agentes con supervisor, una API asíncrona y trazabilidad completa.

> **Estado:** en construcción. Este README se completa al final del proyecto (arquitectura, diagrama del grafo, cómo levantarlo con un solo comando y evidencia de trazas).

## Qué hace

Recibe un contrato de alquiler (texto) y una pregunta, y devuelve un informe con las cláusulas riesgosas y los artículos que las respaldan, siempre citando la fuente. Las acciones con efecto (por ejemplo, enviar el informe) esperan la aprobación de una persona.

> Este sistema es una herramienta de apoyo. No reemplaza el asesoramiento de un abogado.

## Estructura

```
src/tenant_copilot/
  core/           configuración por variables de entorno y logging
  domain/         reglas de negocio puras y modelos Pydantic (sin I/O)
  rag/            ingesta, recuperación híbrida y respuestas con citas
  tools/          herramientas de los agentes, validadas con Pydantic
  agents/         investigador y analista
  graph/          estado compartido, supervisor, aprobación humana y ensamblado del grafo
  persistence/    estado de los jobs y checkpointer en Redis
  observability/  trazas en LangSmith y redacción de datos personales
  api/            FastAPI: rutas, esquemas y worker en segundo plano
mcp_server/       servidor MCP independiente (índices oficiales y servicios cercanos)
data/corpus/      normativa extraída de fuentes oficiales (ver data/corpus/SOURCES.md)
data/samples/     contratos sintéticos para pruebas y demo
docs/adr/         decisiones de arquitectura
scripts/          utilidades (ingesta, pruebas con evidencia)
tests/
```

## Decisiones de arquitectura

Registradas en [`docs/adr/`](docs/adr/).

## Requisitos

Python 3.12 o superior.
