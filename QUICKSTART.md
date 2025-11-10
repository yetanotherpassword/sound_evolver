# Sound Evolution - Quick Start

Get neural network sound evolution running in 5 minutes!

## Installation

```bash
cd /home/acampton/meteor/sound_evolution
./install.sh
```

Wait for installation (~5 minutes).

## Basic Usage

### 1. Evolve a Single Sound

```bash
python3 sound_evolver.py your_audio.wav
```

**What happens:**
1. Trains VAE on your audio (~2 minutes)
2. Evolves through 10 generations (~3 minutes)
3. Saves 30 best variations to `./evolved_sounds/`

**Output:**
```
evolved_sounds/
├── evolved_20241111_123456_gen1_rank1_score0.872.wav
├── evolved_20241111_123456_gen3_rank1_score0.891.wav
├── evolved_20241111_123456_gen5_rank1_score0.885.wav
└── ... (30 files total)
```

### 2. Merge Multiple Sounds

```bash
python3 sound_evolver.py sound1.wav sound2.wav sound3.wav
```

**What happens:**
1. Harmonically merges the sounds (removes harsh interference)
2. Saves merged file
3. Evolves the merged sound
4. Saves variations

Perfect for:
- Combining instruments
- Blending vocals with synths
- Creating hybrid sounds

### 3. Customize Evolution

```bash
python3 sound_evolver.py input.wav \
    --generations 20 \
    --population 30 \
    --mutation-rate 0.2 \
    --format mp3
```

**Parameters:**
- `--generations` - More = more variety (default: 10)
- `--population` - More = more exploration (default: 20)
- `--mutation-rate` - Higher = wilder variations (default: 0.1)
- `--format` - wav or mp3 (default: wav)

## Understanding the Output

### Filename Format

```
evolved_20241111_123456_gen5_rank1_score0.891.wav
        └─timestamp─┘   │    │      └─quality─┘
                      gen 5   best
```

**Filename parts:**
- `gen{N}` - Generation number (later = more evolved)
- `rank{N}` - Rank (1 = best in generation)
- `score{X.XXX}` - Pleasantness score (0-1, higher = better)

**Quality scores:**
- 0.85+ : Excellent (very pleasant, harmonic)
- 0.70-0.85 : Good (musical, interesting)
- 0.50-0.70 : Okay (some nice qualities)
- Below 0.50 : Needs work (noisy or harsh)

### Listen to Results

Results are sorted by score, so **start with the highest scoring files**.

**Tips:**
- Try files from different generations
- Look for unusual but high-scoring sounds
- Rank 1 files are usually best

## Common Use Cases

### 1. Create Ambient Textures

```bash
python3 sound_evolver.py synth_pad.wav \
    --generations 15 \
    --mutation-rate 0.1
```

**Result:** Subtle, evolving variations perfect for backgrounds

### 2. Experimental Sound Design

```bash
python3 sound_evolver.py weird_noise.wav \
    --generations 30 \
    --mutation-rate 0.3 \
    --population 50
```

**Result:** Wild, unexpected timbres

### 3. Vocal Transformations

```bash
python3 sound_evolver.py voice.wav \
    --generations 10 \
    --keep-best 5
```

**Result:** Ethereal, processed vocal textures

### 4. Blend Instruments

```bash
python3 sound_evolver.py guitar.wav piano.wav \
    --merge-method harmonic
```

**Result:** Hybrid instrument sound

## Tuning for Different Results

### Want Subtle Variations?

```bash
--generations 5 --mutation-rate 0.05
```

### Want Wild Experiments?

```bash
--generations 30 --mutation-rate 0.3 --population 50
```

### Want Best Quality?

```bash
--train-epochs 100 --keep-best 1
```

### Want Fast Results?

```bash
--generations 5 --population 10 --train-epochs 20
```

## Merge Methods

When using multiple input files:

### Harmonic (Default - Best for Music)

```bash
--merge-method harmonic
```

Extracts and blends harmonic components. Smoothest, most musical.

**Best for:** Instruments, vocals, tonal sounds

### Average (Fast)

```bash
--merge-method average
```

Simple spectral averaging.

**Best for:** Quick experiments

### Blend (Energy-Weighted)

```bash
--merge-method blend
```

Balances based on loudness.

**Best for:** Sounds with different volumes

## Tips for Best Results

### Input Audio

✅ **Use:**
- Clean recordings
- 3-10 second clips
- WAV format
- Clear, distinct sounds

❌ **Avoid:**
- Very long files (>30 seconds)
- Heavily compressed MP3s
- Silent or near-silent audio
- Extreme distortion

### Evolution Settings

**For musical results:**
- Keep mutation rate low (0.05-0.15)
- Use more generations (15-30)
- Keep population moderate (20-30)

**For experimental results:**
- Increase mutation rate (0.2-0.4)
- Use many generations (30-50)
- Use large population (50-100)

## Example Workflow

### Complete Session

```bash
# 1. Install
./install.sh

# 2. Prepare audio (3-5 second clips work best)
# Save as input1.wav, input2.wav

# 3. Single sound evolution
python3 sound_evolver.py input1.wav

# 4. Listen to results in evolved_sounds/
# Pick your favorites

# 5. Try merging
python3 sound_evolver.py input1.wav input2.wav \
    --merge-method harmonic

# 6. Experiment with settings
python3 sound_evolver.py input1.wav \
    --generations 20 \
    --mutation-rate 0.2 \
    --output-dir ./experiments

# 7. Export as MP3
python3 sound_evolver.py best_sound.wav \
    --format mp3 \
    --generations 15
```

## Troubleshooting

### Installation Fails

```bash
# Update pip
pip3 install --upgrade pip

# Install dependencies manually
pip3 install torch librosa soundfile scipy numpy
```

### "Out of memory" Error

```bash
# Use shorter audio clips
# Or reduce population size
python3 sound_evolver.py input.wav --population 10
```

### Poor Quality Results

```bash
# Increase training
python3 sound_evolver.py input.wav --train-epochs 100

# Or use higher quality input audio
```

### Evolution Takes Too Long

```bash
# Reduce generations and population
python3 sound_evolver.py input.wav \
    --generations 5 \
    --population 10 \
    --train-epochs 30
```

## Full Options

```bash
python3 sound_evolver.py --help
```

**Key options:**
- `--output-dir DIR` - Output directory
- `--generations N` - Evolution generations (default: 10)
- `--population N` - Population size (default: 20)
- `--keep-best N` - Best per generation (default: 3)
- `--mutation-rate FLOAT` - Mutation strength (default: 0.1)
- `--merge-method METHOD` - average/harmonic/blend
- `--train-epochs N` - VAE training (default: 50)
- `--format FORMAT` - wav/mp3
- `--device DEVICE` - cpu/cuda

## What Makes This Special?

### Compared to Traditional Audio Effects:

**Traditional:** Apply preset effects (reverb, delay, distortion)
**Sound Evolution:** AI learns and generates novel variations

### Compared to Manual Sound Design:

**Manual:** Hours of tweaking parameters
**Sound Evolution:** Automatic exploration of thousands of variations

### Compared to Random Generation:

**Random:** Mostly noise and garbage
**Sound Evolution:** Guided by pleasantness scoring

## Next Steps

1. **Experiment** - Try different sounds and settings
2. **Iterate** - Use evolved sounds as new inputs
3. **Combine** - Merge your favorite results
4. **Share** - Use in your music/sound design

## Performance

**Typical times (CPU):**
- 3-second audio, 10 generations: ~5 minutes
- 10-second audio, 20 generations: ~15 minutes
- Multiple merging: +2 minutes

**GPU speedup:**
```bash
python3 sound_evolver.py input.wav --device cuda
```
5-10x faster if CUDA available

---

**Ready to evolve some sounds?** 🎵🧬

See [README.md](README.md) for detailed documentation.
