# Third-Party Notices

BioVertebra-ML-GAN contains or adapts code from the projects below. Their
copyright notices and license terms are preserved in `LICENSES/`.

| Component | BioVertebra paths | Upstream project | License |
| --- | --- | --- | --- |
| HealthiVert-GAN | Portions of `biovertebra/gan/` and associated GAN workflows | <https://github.com/zhibaishouheilab/HealthiVert-GAN> | MIT |
| generative-inpainting-pytorch | `biovertebra/gan/networks/inpaint_networks.py`, `biovertebra/gan/networks/inpaint_tools.py`, and related no-HGAM ablation code | <https://github.com/DAA233/generative-inpainting-pytorch> | MIT |
| pytorch-CycleGAN-and-pix2pix | Pix2Pix/base-model/network utilities under `biovertebra/gan/networks/` | <https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix> | BSD |
| NeuroML spine straightening code | `biovertebra/preprocessing/straighten/` | <https://github.com/neuro-ml/straighten> | MIT |

These notices apply to the identified third-party portions. The remaining
original BioVertebra code is licensed under the repository's top-level MIT
license. Dataset licenses are separate. The [bundled VerSe example](examples/verse/README.md)
is distributed under CC BY-SA 4.0; the original image dataset is obtained from its authors.
