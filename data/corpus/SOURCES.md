# Corpus sources

Retrieved on **2026-11-21**. Raw HTML pages are not stored in the repository; only the extracted text is.

| File | Content | Source URL | Raw size (bytes) | SHA-256 (first 16) | License |
|---|---|---|---|---|---|
| `ley_simple_alquileres.md` | Ley simple: Alquileres (Ministerio de Justicia) | https://www.argentina.gob.ar/alquileres | 42572 | `9b7126a5bc193d68` | CC BY 4.0 (contenidos de Argentina.gob.ar) |
| `ccyc_locacion.md` | CCyC arts. 1187-1226 (locación) | https://servicios.infoleg.gob.ar/infolegInternet/anexos/235000-239999/235975/texact.htm | 1300281 | `82a773a1222dab22` | No verificada (texto oficial publicado por InfoLEG) |
| `ccyc_contratos_generales.md` | CCyC arts. 765, 766, 958, 960, 989 | https://servicios.infoleg.gob.ar/infolegInternet/anexos/235000-239999/235975/texact.htm | 1300281 | `82a773a1222dab22` | No verificada (texto oficial publicado por InfoLEG) |
| `dnu_70_2023_locaciones.md` | DNU 70/2023 arts. 249-263 | https://www.argentina.gob.ar/normativa/nacional/decreto-70-2023-395521/texto | 296511 | `358206b8948cb0f4` | CC BY 4.0 (contenidos de Argentina.gob.ar) |
| `ley_27551_original.md` | Ley 27.551 (texto original, derogada) | https://www.argentina.gob.ar/normativa/nacional/norma-339378/texto | 57338 | `49bdf97c90e1bcc2` | CC BY 4.0 (contenidos de Argentina.gob.ar) |

## Currency (vigencia) notes

- The InfoLEG consolidated text of the CCyC already incorporates the changes made by DNU 70/2023 and annotates each modified article (`estado` field).
- Articles 1202, 1204, 1204 bis and 1221 bis are repealed by the DNU; they are kept as `derogado` entries so the system can say so.
- Ley 27.551 is repealed by art. 249 of the DNU, but the InfoLEG consolidated text still shows CCyC arts. 1203, 1209 and 1222 with the wording introduced by Ley 27.551, and art. 1201 with the wording introduced by art. 3 of Ley 27.737 (B.O. 17/10/2023). The original Ley 27.551 text is kept for reference and for contracts signed while it was in force.
- Open question: why the consolidated text keeps those articles after the repeal of Ley 27.551 was not analysed. Rely on the `estado` field and do not interpret it beyond what each article says.
- Press reports (not official sources) say contracts signed up to 29/12/2023 remain under the previous regime. No transitional rule was found in the DNU text with a simple search; treat this rule as unverified.
- Pending bill: the 'Ley de Inviolabilidad de la Propiedad Privada' was sent to the Senate in March 2026 (press reports). It would shorten the payment notice period and speed up evictions. It is NOT law and is NOT indexed. Approval status was not confirmed.
- The Ministry of Justice page does not show an update date.

## Extraction counts

- ccyc_locacion articles: 42
- ccyc_contratos_generales articles: 5
- dnu articles: 15
- ley_27551 articles: 24
- ley_simple sections: 11
