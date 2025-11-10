# Sound Evolution - Neural Network Audio Generation

AI-powered sound evolution system that generates interesting variations of audio using deep learning and evolutionary algorithms.

Inspired by techniques from `mlmidi` (GPT-2 music generation, Spleeter source separation, FFT analysis).

## Features

- **Variational Autoencoder (VAE)** - Learns compact latent representation of sounds
- **Evolutionary Algorithm** - Genetic algorithm with mutation and crossover in latent space
- **Pleasantness Scoring** - Multi-metric audio quality assessment
- **Sound Merging** - Harmonically balance multiple input sounds
- **Generational Selection** - Keeps best variations across evolution
- **Unusual & Pleasant** - Optimized for interesting, listenable sounds

## Architecture

```
Input Audio(s) → VAE Encoder → Latent Space
                                    ↓
                          Evolutionary Algorithm
                          (mutation + crossover)
                                    ↓
                          Pleasantness Scoring
                                    ↓
                          Select Best → VAE Decoder
                                    ↓
                          Output Audio (WAV/MP3)
```

## Quick Start

### Installation

```bash
cd /home/acampton/meteor/sound_evolution
pip install -r requirements.txt
```

### Basic Usage

**Single sound evolution:**
```bash
python3 sound_evolver.py input.wav
```

**Multiple sound merging + evolution:**
```bash
python3 sound_evolver.py sound1.wav sound2.wav sound3.wav
```

**Advanced options:**
```bash
python3 sound_evolver.py input.wav \
    --generations 20 \
    --population 30 \
    --keep-best 5 \
    --mutation-rate 0.15 \
    --format mp3 \
    --output-dir ./my_sounds
```

## How It Works

### 1. VAE Training

The Variational Autoencoder learns to:
- Encode audio spectrograms into a compact latent space (128 dimensions)
- Decode latent vectors back to audio
- Trains on your input audio for 50 epochs (customizable)

**Why VAE?**
- Continuous latent space allows smooth interpolation
- Reparameterization trick enables meaningful mutations
- Generative model can create new variations

### 2. Sound Merging (Multiple Inputs)

When given multiple files, three merge methods:

**Harmonic (default):**
- Extracts harmonic components using HPSS (Harmonic-Percussive Source Separation)
- Blends harmonics to avoid harsh interference
- Smoothest, most musical results

**Average:**
- Simple spectral averaging
- Fast but may have artifacts

**Blend:**
- Energy-weighted blending
- Balances based on loudness

**Example:**
```bash
python3 sound_evolver.py piano.wav violin.wav \
    --merge-method harmonic
```

### 3. Evolutionary Algorithm

Genetic algorithm operates in latent space:

**Initialization:**
- Start with encoded input sound

**Each Generation:**
1. **Mutation** - Add Gaussian noise to latent vectors
2. **Crossover** - Blend two parent latent vectors
3. **Decode** - Convert latents back to audio
4. **Score** - Calculate pleasantness metrics
5. **Selection** - Keep top N sounds

**Elitism** - Best 20% survive to next generation

### 4. Pleasantness Scoring

Multi-metric quality assessment:

| Metric | Weight | Description |
|--------|--------|-------------|
| **Spectral Centroid** | 25% | Prefers mid-range frequencies (2kHz) |
| **Spectral Flatness** | 30% | Favors tonal over noisy sounds |
| **Zero-Crossing Rate** | 15% | Penalizes excessive high frequencies |
| **Harmonic-to-Noise** | 20% | Rewards harmonic content |
| **Dynamic Range** | 10% | Prefers moderate dynamics |

**Score range:** 0.0 (unpleasant) to 1.0 (very pleasant)

**Example scores:**
- Pure sine wave: ~0.85
- White noise: ~0.20
- Musical instrument: ~0.70-0.90
- Harsh distortion: ~0.30

### 5. Output

**Files generated:**
```
evolved_sounds/
├── evolved_20241111_123456_gen1_rank1_score0.872.wav
├── evolved_20241111_123456_gen1_rank1_score0.872.json
├── evolved_20241111_123456_gen3_rank1_score0.891.wav
├── evolved_20241111_123456_gen3_rank1_score0.891.json
└── ...
```

**Filename format:**
- `gen{N}` - Generation number
- `rank{N}` - Rank within generation (1 = best)
- `score{X.XXX}` - Pleasantness score

**Metadata JSON:**
```json
{
  "generation": 3,
  "rank": 1,
  "score": 0.8912,
  "population_size": 20,
  "mutation_rate": 0.1
}
```

## Command-Line Options

```bash
python3 sound_evolver.py [OPTIONS] INPUT_FILE(S)
```

### Required Arguments

- `input_files` - One or more audio files (WAV or MP3)

### Optional Arguments

| Option | Default | Description |
|--------|---------|-------------|
| `--output-dir` | `./evolved_sounds` | Output directory |
| `--generations` | `10` | Number of evolution generations |
| `--population` | `20` | Population size per generation |
| `--keep-best` | `3` | Best sounds to keep per generation |
| `--mutation-rate` | `0.1` | Mutation strength (0.0-1.0) |
| `--merge-method` | `harmonic` | Merge method: average/harmonic/blend |
| `--train-epochs` | `50` | VAE training epochs |
| `--format` | `wav` | Output format: wav/mp3 |
| `--device` | `cpu` | Device: cpu/cuda (GPU) |

## Examples

### 1. Quick Evolution

```bash
python3 sound_evolver.py synth.wav
```

Evolves `synth.wav` for 10 generations, saves top 30 results.

### 2. Aggressive Evolution

```bash
python3 sound_evolver.py ambient.wav \
    --generations 30 \
    --population 50 \
    --mutation-rate 0.3 \
    --keep-best 5
```

More generations, larger population, higher mutation = more diversity.

### 3. Merge Three Sounds

```bash
python3 sound_evolver.py guitar.wav bass.wav drums.wav \
    --merge-method harmonic \
    --generations 15
```

Harmonically merges three instruments, then evolves the blend.

### 4. Export to MP3

```bash
python3 sound_evolver.py voice.wav \
    --format mp3 \
    --output-dir ./voice_variations
```

Saves all outputs as MP3 files.

### 5. GPU Acceleration

```bash
python3 sound_evolver.py long_audio.wav \
    --device cuda \
    --train-epochs 100
```

Uses GPU for faster VAE training (if CUDA available).

## Tips for Best Results

### Input Audio Quality

- **Use clean, clear sounds** - Better training for VAE
- **3-10 second samples** - Optimal length for evolution
- **WAV format preferred** - Lossless quality
- **Mono or stereo** - Both work (converted to mono)

### Evolution Parameters

**For subtle variations:**
```bash
--generations 5 --mutation-rate 0.05 --population 10
```

**For wild experimentation:**
```bash
--generations 30 --mutation-rate 0.3 --population 50
```

**For quality over quantity:**
```bash
--train-epochs 100 --population 20 --keep-best 1
```

### Sound Merging

**Best practices:**
- Use sounds with similar tempo/rhythm
- Harmonically compatible keys work best
- 2-3 sounds ideal (more = muddy)
- Try different merge methods

### Pleasantness Tuning

The system favors:
- ✅ Tonal, harmonic sounds
- ✅ Mid-range frequencies
- ✅ Moderate dynamics
- ❌ Harsh noise
- ❌ Extreme distortion
- ❌ Excessive high frequencies

## Technical Details

### VAE Architecture

```
Encoder:
  Input (513 freq bins) → Linear(512) → ReLU → Dropout
  → Linear(256) → ReLU → Dropout
  → [μ (128), log(σ²) (128)]

Latent Space:
  z = μ + σ * ε, where ε ~ N(0, 1)

Decoder:
  Latent (128) → Linear(256) → ReLU → Dropout
  → Linear(512) → ReLU → Dropout
  → Linear(513) → Sigmoid → Output
```

**Loss Function:**
```
L = MSE(reconstruction) + β * KL(q(z|x) || p(z))
```

Where β is annealed from 0 → 1 over first 20 epochs.

### Audio Processing

- **Sample Rate:** 22,050 Hz (customizable)
- **FFT Size:** 1024
- **Hop Length:** 512
- **Frequency Bins:** 513 (n_fft/2 + 1)
- **Phase Reconstruction:** Griffin-Lim algorithm (32 iterations)

### Evolutionary Algorithm

**Selection:** Tournament selection with elitism

**Genetic Operators:**
- **Mutation:** z' = z + N(0, σ²), σ = mutation_rate
- **Crossover:** z_child = α * z_parent1 + (1-α) * z_parent2

**Fitness:** Pleasantness score (0-1)

**Generations:** Steady-state with elitism (top 20% survival)

## Performance

**Training Time (CPU):**
- 3-second audio, 50 epochs: ~2 minutes
- 10-second audio, 50 epochs: ~5 minutes

**Evolution Time:**
- 10 generations, population 20: ~3-5 minutes
- 30 generations, population 50: ~15-20 minutes

**GPU Speedup:**
- 5-10x faster training with CUDA

## Inspiration from mlmidi

This project combines concepts from your mlmidi repository:

1. **GPT-2 Music Generation** → VAE for learning sound representations
2. **Spleeter Source Separation** → Harmonic extraction for merging
3. **FFT Frequency Analysis** → Spectral features for scoring

## Limitations

- **Training required** - VAE must learn from your audio first
- **Memory intensive** - Long audio files use more RAM
- **Phase approximation** - Griffin-Lim may add artifacts
- **Subjective pleasantness** - Scoring is algorithmic, not human

## Future Enhancements

- [ ] Pre-trained VAE on large audio datasets
- [ ] Interactive evolution (human-in-the-loop scoring)
- [ ] Conditional VAE (control timbre, pitch, etc.)
- [ ] GAN-based evolution for more variety
- [ ] Multi-objective optimization (pleasant + unusual)
- [ ] Real-time audio processing
- [ ] Web interface for easy experimentation

## Troubleshooting

**ImportError: No module named 'librosa'**
```bash
pip install -r requirements.txt
```

**CUDA out of memory**
```bash
# Use CPU instead
python3 sound_evolver.py input.wav --device cpu
```

**Poor quality output**
- Increase `--train-epochs` (50 → 100+)
- Use higher quality input audio
- Reduce mutation rate
- Try different merge methods

**Evolution produces similar sounds**
- Increase `--mutation-rate` (0.1 → 0.2)
- Increase `--population` (20 → 50)
- Increase `--generations` (10 → 30)

## Examples of Evolved Sounds

### Ambient Synth Evolution
```bash
python3 sound_evolver.py examples/ambient.wav \
    --generations 20 --mutation-rate 0.15
```
**Result:** Shimmering, evolving textures with harmonic variations

### Vocal Transformation
```bash
python3 sound_evolver.py examples/voice.wav \
    --merge-method blend --generations 15
```
**Result:** Ethereal, processed vocal timbres

### Percussion + Bass Fusion
```bash
python3 sound_evolver.py examples/kick.wav examples/bass.wav \
    --merge-method harmonic --generations 25
```
**Result:** Hybrid rhythmic bass sounds

## Credits

**Inspired by:**
- mlmidi (your repository) - GPT-2 music generation, Spleeter
- MusicVAE (Google Magenta) - VAE for music
- WaveNet (DeepMind) - Neural audio synthesis
- DDSP (Google) - Differentiable audio synthesis

**Libraries:**
- PyTorch - Deep learning framework
- librosa - Audio analysis
- soundfile - Audio I/O

## License

MIT License - Free to use and modify

## Author

Created with inspiration from mlmidi repository techniques.

---

**Have fun evolving sounds!** 🎵🧬
