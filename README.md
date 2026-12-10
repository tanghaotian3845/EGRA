# EGRA

Code for **Evidence-Grounded Reliable Anchoring for Interactive Text-to-Image Person Re-identification** (ACM MM 2026).

## Requirements

- Python 3.10
- PyTorch 2.8.0 (CUDA 12.8), torchvision 0.23.0
- vLLM 0.11.0
- transformers 4.57.1 (vLLM 0.11 requires transformers 4.x)
- qwen-vl-utils, easydict, ftfy, prettytable, nltk, openai
- 2 GPUs for vLLM inference (`tensor_parallel_size=2`)

```bash
conda create -n egra python=3.10
conda activate egra
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install vllm==0.11.0 transformers==4.57.1 qwen-vl-utils easydict ftfy prettytable nltk openai
```

Datasets: [CUHK-PEDES, ICFG-PEDES, RSTPReid](https://github.com/anosorae/IRRA/). MLLM: [Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct).

## Citation

```bibtex
@inproceedings{tang2026evidence,
  title={Evidence-Grounded Reliable Anchoring for Interactive Text-to-Image Person Re-identification},
  author={Tang, Haotian and Yao, Li and Zhang, Yuanyang},
  booktitle={Proceedings of the 34th ACM International Conference on Multimedia},
  pages={9462--9470},
  year={2026}
}
```

## Acknowledgement

This code is built upon [ICL](https://github.com/QinYang79/ICL) (CVPR 2025).
