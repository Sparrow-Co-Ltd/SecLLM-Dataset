---
license: cc-by-4.0
language:
  - en
pretty_name: SecLLM-Dataset
task_categories:
  - text-generation
  - text-classification
tags:
  - security
  - vulnerability-detection
  - static-analysis
  - sast
  - code
  - java
  - javascript
  - typescript
  - python
  - go
  - c
  - cpp
size_categories:
  - 10K<n<100K
extra_gated_prompt: |-
  ## Terms of Use for The Stack

  The `entireCode` field of this dataset holds source files from [bigcode/starcoderdata](https://huggingface.co/datasets/bigcode/starcoderdata), which is distributed under the Terms of Use for The Stack. By accessing this dataset you agree to those terms:

  1. The Stack is a collection of source code from repositories with various licenses. Any use of all or part of the code gathered in The Stack must abide by the terms of the original licenses, including attribution clauses when relevant. We facilitate this by providing provenance information for each data point.
  2. The Stack is regularly updated to enact validated data removal requests. By clicking on "Access repository", you agree to update your own version of The Stack to the most recent usable version specified by the maintainers in [the following thread](https://huggingface.co/datasets/bigcode/the-stack/discussions/7). If you have questions about dataset versions and allowed uses, please also ask them in the dataset's [community discussions](https://huggingface.co/datasets/bigcode/the-stack/discussions/new). We will also notify users via email when the latest usable version changes.
  3. To host, share, or otherwise provide access to The Stack dataset, you must include [these Terms of Use](https://huggingface.co/datasets/bigcode/the-stack#terms-of-use-for-the-stack) and require users to agree to it.
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/input_only/*.jsonl
---

# SecLLM-Dataset

A static-analysis-based dataset of security vulnerability findings for LLM training and evaluation.
It has 9,895 records from real open-source files in seven languages (Java, JavaScript,
TypeScript, Python, Go, C, C++). Each record is one finding reported by Sparrow SAST, with the license
of its source file; the records have no patches.

## Composition

| Language | File | Records |
|---|---|---|
| Java | `data/input_only/java.jsonl` | 3,782 |
| C++ | `data/input_only/cpp.jsonl` | 2,710 |
| C | `data/input_only/c.jsonl` | 1,220 |
| Python | `data/input_only/python.jsonl` | 898 |
| Go | `data/input_only/go.jsonl` | 621 |
| JavaScript | `data/input_only/javascript.jsonl` | 430 |
| TypeScript | `data/input_only/typescript.jsonl` | 234 |
| **Total** | | **9,895** |

Each record has three top-level fields:

| Field | Type | Description |
|---|---|---|
| `id` | string | SHA-256 identifier, unique per record |
| `license` | object | License and origin of the source file; fields below |
| `input` | object | The finding; fields below |

| `license` field | Type | Description |
|---|---|---|
| `spdx` | array of string | SPDX identifiers of the licenses of the source repository |
| `repo` | string | Source repository (`owner/name`) |
| `path` | string | Path of the file in that repository |
| `repo_head_hexsha` | string | Commit of the repository head recorded upstream |
| `stack_hexsha` | string | Identifier (hexsha) of the file in The Stack |
| `match` | string | How the file was matched to The Stack: `exact_blob` (same content, 7,950 records) or `repo_path` (repository and path, 1,945 records) |

| `input` field | Type | Description |
|---|---|---|
| `fileExtension` | string | Extension of the source file (e.g. `.java`) |
| `programmingLanguage` | string | Programming language (e.g. `Java`) |
| `issueNameEn` | string | Vulnerability type name |
| `issueDescriptionEn` | string | Vulnerability type description |
| `issueLineNumber` | int | Reported line (1-based, in `entireCode`) |
| `entireCode` | string | Full text of the source file |
| `dangerousExampleEn` | string | Predefined vulnerable example for the type (not taken from `entireCode`) |
| `safeExampleEn` | string | Predefined safe example for the type |
| `contexts` | array | Analyzer data-flow trace (source → branch → sink): `lineNo`, `eventType`, `messageKey`, `params` |

All `input` fields are in English. Source files are unmodified, so 46 `entireCode` values contain Korean text.
Most `repo_path` matches are files whose text differs from The Stack only by the upstream PII placeholders.
The Hub shows the data as a single `train` split for loading convenience; there is no official
train/validation/test split.

## License

The compilation and annotations are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This covers the selection, structure, and schema of
the dataset, the type names, descriptions, and examples (`issueNameEn`, `issueDescriptionEn`,
`dangerousExampleEn`, `safeExampleEn`), and the analyzer results (`issueLineNumber`, `contexts`).

The source code in `entireCode` is **not** covered by CC BY 4.0 and keeps its original licenses. Check the file's
header before reusing or redistributing any `entireCode`.

`license.spdx` lists the licenses recorded upstream for the source repository. Not all of them are permissive in
the usual sense: some, such as MS-PL, NASA-1.3, Artistic-1.0/2.0, or BSD-4-Clause, carry conditions beyond
attribution, so check the license before reuse. The upstream corpus selected code
by repository-level license, not by file, so a file can still carry a different notice. When a file's own header
states a license, that header governs the file, even if it differs from `license.spdx`.

495 records were removed by an automated screen of `entireCode` for such notices or for embedded secrets: source
files with GPL-family license text (GPL, LGPL, AGPL, and LGPL-based licenses such as wxWindows and Qwt) anywhere in
the file (375); with EPL (22), CDDL (12), MPL or an MPL-derived license (13), other copyleft or source-available
terms such as the Business Source License, Server Side Public License, Elastic License, PolyForm, EUPL, APSL,
CeCILL, or CC BY-SA (26), a non-commercial or research-only restriction (15), or a proprietary, confidential, or
vendor-only notice (48) in the first 60 lines; or with a private-key block (5). Files that offer a GPL-family license
as one of several choices were removed as well. Some files match more than one of these. Files whose header names a
license that also appears in `license.spdx`, such as MS-PL, NASA-1.3, or Artistic, were kept; they carry the
conditions of that license.

The screen matches known license names and phrases, so it is best-effort: a file can still carry a notice it did not
recognize. If you find one, report it in the Community tab and the record will be removed.

## Terms of Use for The Stack

The source files in `entireCode` come from
[bigcode/starcoderdata](https://huggingface.co/datasets/bigcode/starcoderdata), which is distributed
under the Terms of Use for The Stack. Those terms apply to the source files in this dataset, and you
must agree to them to use it:

1. The Stack is a collection of source code from repositories with various licenses. Any use of all or part of the code gathered in The Stack must abide by the terms of the original licenses, including attribution clauses when relevant. We facilitate this by providing provenance information for each data point.
2. The Stack is regularly updated to enact validated data removal requests. By clicking on "Access repository", you agree to update your own version of The Stack to the most recent usable version specified by the maintainers in [the following thread](https://huggingface.co/datasets/bigcode/the-stack/discussions/7). If you have questions about dataset versions and allowed uses, please also ask them in the dataset's [community discussions](https://huggingface.co/datasets/bigcode/the-stack/discussions/new). We will also notify users via email when the latest usable version changes.
3. To host, share, or otherwise provide access to The Stack dataset, you must include [these Terms of Use](https://huggingface.co/datasets/bigcode/the-stack#terms-of-use-for-the-stack) and require users to agree to it.

## Where to ask

> The Hugging Face Community tab covers questions about a specific Hugging Face revision; Discord is for chat only and never makes decisions; vulnerabilities and personal data are never posted publicly on any of them.

- Questions about this Hub revision: the Community tab of this repository.
- Wrong labels, false positives, or license notices the screen missed: the Community tab of this repository.

When you ask in the Community tab, include:

- The revision (commit) of this repository you loaded
- Your `datasets` library, Python, and OS versions
- The expected and actual result, with a minimal reproduction
- The record file and 1-based line number, if a specific record is involved

## Revision sync

| Release | HF dataset revision | HF model revision | Known issues |
|---|---|---|---|
| Set at upload | Set at upload | — | Source files keep their original licenses (see License) |

SHA-256 of the data files:

| File | SHA-256 |
|---|---|
| `data/input_only/c.jsonl` | `2c2f41e5f55c7c17f35314c9dc3167f222630f6e4ab721f6a63eb9e336ebcf81` |
| `data/input_only/cpp.jsonl` | `be0f0e2913b8d571192cb10f182a4702bbafd51dcf6ccdd84918be1d5688e22e` |
| `data/input_only/go.jsonl` | `588ef86d37f6a4a943b5f01f5378c743a4d4b5496cb00c62bf17eaf144ff1849` |
| `data/input_only/java.jsonl` | `5688099fec01553ccaa9512b53800b20d5f949cffda4d4a9b339ca3b6b8d6e36` |
| `data/input_only/javascript.jsonl` | `253458c8574fb2e3d3ad83b87cb032fe7b426f58c22a6788848c68966ef44467` |
| `data/input_only/python.jsonl` | `2a4f25fc378890efbc2695deef8775d094902dbea8b09ada5fa3a17fac7db12b` |
| `data/input_only/typescript.jsonl` | `6677a7289df8d67b3a371d54c525fc65ccd0e54d8f550a1e714b7a3d91082cfc` |

## Citation

```bibtex
@misc{secllm_dataset,
  title        = {SecLLM-Dataset},
  author       = {{Sparrow Co., Ltd.}},
  year         = {2026},
  howpublished = {Hugging Face},
  url          = {https://huggingface.co/datasets/sparrow-co-ltd/SecLLM-Dataset}
}
```
