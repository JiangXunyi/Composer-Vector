# Composer Vector: Style-steering Symbolic Music Generation in a Latent Space
Composer Vector is a framework for symbolic music generation that allows users to steer the style and characteristics of their compositions in a continuous latent space. By encoding musical input into vectors, applying transformations, and decoding back into music, users can create unique compositions that blend different styles and elements.
![Composer Vector Workflow](assets/figures/Steering Symbolic Music.png)
## Quick Start
```bash
# Clone the repository
git clone https://github.com/JiangXunyi/Composer-Vector.git 
cd composervector
```

```bash
# create a virtual environment
python -m venv env
source env/bin/activate  
pip install -r requirements.txt
```

## Citation
If you use this work in your research, please cite:

```bibtex
@inproceedings{composervector2025,
  title={ComposerVector: Continuous Symbolic Steering for Music Composition},
  author={Xunyi Jiang, Xin Xu},
  booktitle={Proceedings of Music Technology Conference},
  year={2025}
}
```
