# Third-party notices

Auriga Atom adapts the following software under the [Apache License 2.0](LICENSE).

- [WALL-OSS / Wall-X](https://github.com/X-Square-Robot/wall-x) by X Square Robot provided the foundation for the action model, prompt formatting, normalization and inference code. We extracted the inference path, renamed the package and added a standalone checkpoint loader.
- The Qwen3.5 configuration, vision encoder, attention and decoder in `auriga_atom/model` adapt [Hugging Face Transformers](https://github.com/huggingface/transformers). Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved. The adapted code supports the Atom action expert and its cached flow sampler.

The Auriga-Atom action and JiL Judge weights are released under [Apache 2.0](LICENSE). Processor assets retain their respective licenses.

## Auriga L2 MC Judge

The optional confidence scorer in `auriga_atom/model/jil.py` adapts [Auriga’s Atom confidence service](https://github.com/StellarEdge-AI/Auriga/tree/4d9b5fc1cdfce436c3e553b3784f5c8d7eac382/services/atom_confidence). Its license follows.

MIT License

Copyright (c) 2026 StellarEdge AI Technical Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
