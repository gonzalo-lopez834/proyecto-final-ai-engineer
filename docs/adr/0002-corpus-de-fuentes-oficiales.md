# ADR 0002: Corpus de fuentes oficiales y manejo de la vigencia

- **Estado:** aceptada
- **Fecha:** 2026-11-21

## Contexto

La normativa de alquileres cambió varias veces (Ley 27.551, Ley 27.737, DNU 70/2023) y hay un proyecto de ley en trámite. Un RAG que mezcle versiones puede citar una norma derogada.

## Decisión

- Se indexan solo fuentes oficiales con texto nativo (sin OCR): el Código Civil y Comercial consolidado de InfoLEG, el DNU 70/2023, la Ley 27.551 (como referencia) y la página "Ley simple: Alquileres" del Ministerio de Justicia.
- La unidad de recuperación es el **artículo**, para poder citar "art. 1198 CCyC".
- Cada artículo guarda su `estado` (vigente, sustituido por qué norma, o derogado). Los artículos derogados se conservan como entradas vacías, para que el sistema pueda decir que fueron derogados.
- Cada fuente registra su URL, fecha de consulta y huella en `data/corpus/SOURCES.md`. Las respuestas deben indicar la fecha de corte.
- El proyecto de ley en trámite no se indexa porque no es ley.

## Límites conocidos

- La regla "el régimen depende de la fecha de firma del contrato" proviene de prensa y no se verificó en el texto oficial. No se implementa como regla del sistema hasta confirmarla.
- Los artículos 1203, 1209 y 1222 conservan la redacción de la Ley 27.551 y el 1201 la de la Ley 27.737 en el texto consolidado de InfoLEG. No se analizó por qué. El sistema se apoya en el campo `estado`.
- La licencia de reutilización de InfoLEG no está verificada. Los contenidos de argentina.gob.ar están bajo CC BY 4.0 y se citan.

## Consecuencias

- El corpus es reproducible desde las URLs. Falta incluir un script portable para reconstruirlo.
- Hay que volver a revisar la vigencia antes de cada entrega.
