# ADR 0001: Alcance del sistema y organización en capas

- **Estado:** aceptada
- **Fecha:** 2026-11-21

## Contexto

La entrega final consolida siete pre-entregas (extracción con Pydantic, RAG, agentes con supervisor, API con Redis y trazas) en un único repositorio. La consigna no define un problema concreto, así que hay que elegir uno que use todas las piezas y que se entienda sin conocer el curso.

## Decisión

- **Problema:** un copiloto para inquilinos que revisa contratos de alquiler contra la normativa argentina, con aprobación humana antes de cualquier acción y datos oficiales externos vía MCP.
- **Base de código:** la pre-entrega 7 (API, Redis, aprobación humana, LangSmith) sobre la que se integra el RAG de la pre-entrega 4 y la extracción con Pydantic de la pre-entrega 2.
- **Capas:** `core`, `domain`, `rag`, `tools`, `agents`, `graph`, `persistence`, `observability` y `api`. La lógica de negocio (`domain`) no hace I/O, para poder probarla sin LLM ni Redis. El servidor MCP es un componente aparte, desplegable por separado.
- **Idiomas:** el código, los identificadores y los comentarios están en inglés. La documentación (README y ADRs) está en español, igual que las pre-entregas.

## Alternativas descartadas

- Copiloto de incidentes técnicos, planificador de viajes y analista de licitaciones: menos documentos densos o más trabajo de datos.
- Asistente de fotografía analógica con manuales escaneados: exige OCR y los manuales tienen derechos reservados. Queda como proyecto aparte.

## Consecuencias

- El sistema trabaja en un dominio legal: cada respuesta debe citar su fuente y declarar que no es asesoramiento legal.
- Los contratos de demostración son sintéticos, para no manejar datos personales reales.
