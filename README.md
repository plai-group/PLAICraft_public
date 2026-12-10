# PLAICraft_public

Public repository for **PLAICraft: Large-Scale Time-Aligned Vision-Speech-Action Dataset for Embodied AI**.

- **Paper:** [arXiv:2505.12707](https://arxiv.org/abs/2505.12707) · [Hugging Face Papers](https://huggingface.co/papers/2505.12707)
- **Dataloader:** See [`dataloader/README.md`](dataloader/README.md) for usage examples (`plaicraft_dataset_fixed_window.py`).

## Data access

The [original release page](https://blog.plaicraft.ai/2025/05/11/download-user-data/) documents the approximately 200-hour multimodal release. Its dataset archive, train and validation metadata archive, and Croissant links returned S3 `NoSuchBucket` when checked on 10 December 2026. [Issue #1](https://github.com/plai-group/PLAICraft_public/issues/1) tracks restored access.

For video-only experiments, [Lifelong PLAICraft](https://huggingface.co/datasets/jason-yoo-108/lifelong-plaicraft) provides a separate release of encoded Minecraft video streams with 73 training and 39 test sessions. Its [reference loader](https://github.com/plai-group/lifelong-vdm) works with those video latents. The multimodal dataloader in this repository expects the matching gameplay files and metadata from the original release.

## Citation

If you use PLAICraft or this dataloader in your research, please cite the paper below. Machine-readable citation metadata is available in [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{he2025plaicraft,
  title         = {PLAICraft: Large-Scale Time-Aligned Vision-Speech-Action Dataset for Embodied AI},
  author        = {Yingchen He and Christian D. Weilbach and Martyna E. Wojciechowska and Yiyuan Sun and Jason Yoo and Yuxuan Zhang and Oluwanifemi A. Adekanye and Chia-Hong Hsu and Vasileios Lioutas and Frank Wood},
  year          = {2025},
  eprint        = {2505.12707},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2505.12707},
  url           = {https://arxiv.org/abs/2505.12707}
}
```

## License

Released under the [MIT License](LICENSE).
