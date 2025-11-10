# Sound Evolution - Technical Architecture

Deep dive into the neural network architecture and algorithms inspired by mlmidi.

## System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                      Sound Evolution System                  │
└─────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
   ┌─────────┐          ┌─────────┐          ┌─────────┐
   │   VAE   │          │Evolutionary│        │Spectral │
   │ Encoder │          │ Algorithm │        │Analyzer │
   │ Decoder │          │           │        │         │
   └─────────┘          └─────────┘          └─────────┘
        │                     │                     │
        └─────────────────────┴─────────────────────┘
                              │
                         Output Audio
```

## Core Components

### 1. Variational Autoencoder (VAE)

**Purpose:** Learn compact latent representation of audio spectrograms

#### Architecture Details

**Encoder:**
```python
Input: Magnitude Spectrogram (513 frequency bins)
    ↓
Linear(513 → 512) + ReLU + Dropout(0.2)
    ↓
Linear(512 → 256) + ReLU + Dropout(0.2)
    ↓
    ├─→ μ (mean): Linear(256 → 128)
    └─→ log(σ²) (log-variance): Linear(256 → 128)
    ↓
Latent Space: z ~ N(μ, σ²)  [128 dimensions]
```

**Decoder:**
```python
Latent Vector: z (128 dimensions)
    ↓
Linear(128 → 256) + ReLU + Dropout(0.2)
    ↓
Linear(256 → 512) + ReLU + Dropout(0.2)
    ↓
Linear(512 → 513) + Sigmoid
    ↓
Output: Reconstructed Spectrogram (513 frequency bins)
```

#### Loss Function

```
Total Loss = Reconstruction Loss + β * KL Divergence

Reconstruction Loss:
    MSE(x, x̂) = (1/N) Σ (x_i - x̂_i)²

KL Divergence:
    KL(q(z|x) || p(z)) = -0.5 * Σ (1 + log(σ²) - μ² - σ²)

β-annealing:
    β = min(1.0, epoch / 20)
    Gradually increases from 0 → 1 over first 20 epochs
```

**Why β-annealing?**
- Early epochs: Focus on reconstruction (β ≈ 0)
- Later epochs: Balance reconstruction + regularization (β = 1)
- Prevents "posterior collapse" (VAE ignoring latent space)

#### Training Process

```python
for epoch in range(50):
    for batch in dataloader:
        # Forward pass
        x̂, μ, log(σ²) = VAE(x)

        # Compute losses
        recon_loss = MSE(x, x̂)
        kl_loss = KL_divergence(μ, log(σ²))

        # Combined loss with annealing
        β = min(1.0, epoch / 20)
        loss = recon_loss + β * kl_loss

        # Backward pass
        loss.backward()
        optimizer.step()
```

**Optimizer:** Adam with learning rate 1e-3

### 2. Audio Processing Pipeline

#### Spectrogram Conversion

**Audio → Spectrogram:**
```python
STFT Parameters:
- n_fft: 1024 (FFT window size)
- hop_length: 512 (stride between windows)
- window: Hann window (default)

Frequency bins: n_fft/2 + 1 = 513
Time frames: audio_length / hop_length

Processing:
1. audio → STFT → complex spectrogram
2. complex → magnitude: |STFT|
3. normalize: mag / (max(mag) + 1e-8)
4. output shape: (513, n_frames)
```

**Spectrogram → Audio:**
```python
Phase Reconstruction: Griffin-Lim Algorithm

Iterative process (32 iterations):
1. Start with random phase
2. Inverse STFT
3. Forward STFT
4. Replace magnitude with target
5. Keep reconstructed phase
6. Repeat until convergence

Result: Audio waveform
```

**Why Griffin-Lim?**
- Phase information lost in VAE (magnitude-only)
- Griffin-Lim reconstructs plausible phase
- 32 iterations provide good quality
- Alternative: Neural vocoders (WaveNet, HiFi-GAN) - future enhancement

### 3. Evolutionary Algorithm

**Type:** Genetic Algorithm with Elitism

#### Population Structure

```python
Generation 0:
    [base_latent]  # Encoded input audio

Generation n:
    [latent_1, latent_2, ..., latent_population_size]
```

#### Genetic Operators

**Mutation:**
```python
def mutate(z, mutation_rate):
    noise = torch.randn_like(z) * mutation_rate
    z_mutated = z + noise
    return z_mutated

# Effect: Explores nearby region in latent space
# Higher rate = more dramatic changes
```

**Crossover:**
```python
def crossover(z1, z2, alpha=0.5):
    z_child = alpha * z1 + (1 - alpha) * z2
    return z_child

# Effect: Combines features from two parents
# α = 0.5: Equal blend
# α can be randomized for variety
```

#### Selection Strategy

```python
def selection(population, fitness_scores):
    # 1. Evaluate all individuals
    scores = [fitness(decode(z)) for z in population]

    # 2. Sort by fitness (descending)
    sorted_pop = sort(population, scores)

    # 3. Elitism: Keep top 20%
    n_elite = max(1, len(population) // 5)
    survivors = sorted_pop[:n_elite]

    # 4. Next generation from survivors
    return survivors
```

#### Evolution Loop

```python
for generation in range(n_generations):
    # 1. Generate new population
    new_population = []
    for i in range(population_size):
        if i < len(survivors):
            # Mutate survivors
            parent = survivors[i]
            child = mutate(parent, mutation_rate)
        else:
            # Crossover random pairs
            p1, p2 = random_sample(survivors, 2)
            child = crossover(p1, p2)
            child = mutate(child, mutation_rate * 0.5)

        new_population.append(child)

    # 2. Decode to audio
    audios = [decode(z) for z in new_population]

    # 3. Calculate fitness
    fitness = [pleasantness_score(a) for a in audios]

    # 4. Select survivors
    survivors = selection(new_population, fitness)

    # 5. Keep best individuals
    best = sorted(zip(audios, fitness))[-keep_best:]
    all_best.extend(best)
```

### 4. Pleasantness Scoring

**Purpose:** Multi-metric audio quality assessment

#### Metrics

**1. Spectral Centroid (Brightness)**
```python
# Measures "center of mass" of spectrum
centroid = Σ(f_i * magnitude_i) / Σ(magnitude_i)

# Scoring: Prefer mid-range (2000 Hz)
optimal = 2000  # Hz
score = 1.0 - |centroid - optimal| / 5000
score = clip(score, 0, 1)

Weight: 25%
```

**2. Spectral Flatness (Tonality)**
```python
# Measures "noisiness" (1 = white noise, 0 = pure tone)
geometric_mean = exp(mean(log(magnitude + ε)))
arithmetic_mean = mean(magnitude)
flatness = geometric_mean / arithmetic_mean

# Scoring: Prefer tonal (lower flatness)
score = 1.0 - flatness

Weight: 30% (highest - most important for pleasantness)
```

**3. Zero-Crossing Rate (Percussiveness)**
```python
# Measures how often signal crosses zero
# High ZCR = noisy/harsh
zcr = count(sign_changes(audio)) / length(audio)

# Scoring: Penalize high ZCR
score = 1.0 - clip(zcr, 0, 1)

Weight: 15%
```

**4. Harmonic-to-Noise Ratio**
```python
# Separate harmonic and percussive components
harmonic, percussive = HPSS(audio)

h_energy = sum(harmonic²)
p_energy = sum(percussive²)
hnr = h_energy / (p_energy + ε)

# Scoring: Normalize to [0, 1]
score = clip(hnr / 10, 0, 1)

Weight: 20%
```

**5. Dynamic Range**
```python
# Measures variation in loudness
rms = root_mean_square(audio)
dynamic_range = max(rms) / (mean(rms) + ε)

# Scoring: Prefer moderate dynamics
score = 1.0 - |log10(dynamic_range + ε)| / 2
score = clip(score, 0, 1)

Weight: 10%
```

#### Combined Score

```python
pleasantness = (
    0.25 * centroid_score +
    0.30 * flatness_score +
    0.15 * zcr_score +
    0.20 * hnr_score +
    0.10 * dynamic_score
)

# Range: [0, 1]
# Higher = more pleasant
```

**Interpretation:**
- 0.85+: Excellent (very pleasant, harmonic, musical)
- 0.70-0.85: Good (interesting, listenable)
- 0.50-0.70: Okay (some nice qualities)
- Below 0.50: Needs improvement (noisy, harsh, or problematic)

### 5. Sound Merging

**Purpose:** Combine multiple audio files with harmonic balancing

#### Methods

**A. Harmonic Method (Default)**
```python
def merge_harmonic(audios):
    harmonics = []
    for audio in audios:
        # Harmonic-Percussive Source Separation
        harmonic, percussive = librosa.hpss(audio)
        harmonics.append(harmonic)

    # Convert to spectrograms
    specs = [magnitude_spectrogram(h) for h in harmonics]

    # Average spectrograms
    merged_spec = mean(specs)

    # Reconstruct audio
    merged_audio = griffin_lim(merged_spec)

    return merged_audio

# Effect: Smooth, musical blend
# Removes percussive conflicts
```

**B. Average Method**
```python
def merge_average(audios):
    specs = [magnitude_spectrogram(a) for a in audios]
    merged_spec = mean(specs)
    merged_audio = griffin_lim(merged_spec)
    return merged_audio

# Effect: Simple, fast
# May have artifacts
```

**C. Blend Method**
```python
def merge_blend(audios):
    specs = [magnitude_spectrogram(a) for a in audios]

    # Energy-weighted blending
    weights = [sum(spec²) for spec in specs]
    weights = weights / sum(weights)

    merged_spec = sum(w * s for w, s in zip(weights, specs))
    merged_audio = griffin_lim(merged_spec)

    return merged_audio

# Effect: Balances based on loudness
```

#### Post-Processing

```python
# Gentle compression to smooth harsh peaks
merged_audio = tanh(merged_audio * 2) / 2

# Effect: Soft clipping, reduces harshness
```

## Inspiration from mlmidi

### Connections to mlmidi Techniques

**1. GPT-2 Music Generation → VAE Sound Generation**
- mlmidi: Token-based sequential generation with transformers
- Sound Evolution: Latent space generation with VAE
- Shared concept: Learn compact representation, sample/generate new instances

**2. Spleeter Source Separation → Harmonic Merging**
- mlmidi: Separates audio into stems (vocals, drums, bass, other)
- Sound Evolution: HPSS separates harmonics for clean merging
- Shared concept: Spectral decomposition for intelligent audio processing

**3. FFT Frequency Analysis → Spectral Features**
- mlmidi: FFT for frequency-domain visualization and analysis
- Sound Evolution: STFT for VAE input, spectral metrics for scoring
- Shared concept: Time-frequency analysis reveals audio structure

### Novel Contributions

**Beyond mlmidi:**
1. **Evolutionary optimization** in latent space (not just generation)
2. **Multi-metric pleasantness scoring** (objective audio quality)
3. **Generational selection** (keeps best variations across evolution)
4. **Harmonic blending** (intelligent multi-sound merging)

## Performance Characteristics

### Computational Complexity

**VAE Training:**
- Time complexity: O(epochs × frames × latent_dim²)
- Space complexity: O(frames × freq_bins)
- Typical: 50 epochs × 10,000 frames × 128² = ~8 billion ops
- CPU time: 2-5 minutes (3-second audio)
- GPU time: 20-60 seconds (5-10x speedup)

**Evolution:**
- Time complexity: O(generations × population × decode_time × score_time)
- Typical: 10 × 20 × 0.5s × 0.2s = ~140 seconds
- Dominant cost: Griffin-Lim phase reconstruction (32 iterations)
- Can parallelize population evaluation (future)

**Sound Merging:**
- Time complexity: O(n_files × audio_length × n_fft)
- Typical: 3 files × 66k samples × 1024 = ~200M ops
- CPU time: <1 second

### Memory Usage

**VAE:**
- Model parameters: ~1M (8 MB)
- Activation memory: ~100 MB (batch_size=128)
- Spectrogram cache: ~10 MB per audio

**Evolution:**
- Population latents: 20 × 128 × 4 bytes = ~10 KB
- Decoded audio: 20 × 66k × 4 bytes = ~5 MB
- Working memory: <100 MB total

## Future Enhancements

### Short-term
- [ ] Pre-trained VAE on large audio dataset (NSynth, FreeSound)
- [ ] Parallel population evaluation (multiprocessing)
- [ ] Better phase reconstruction (neural vocoder)
- [ ] Conditional VAE (control timbre, pitch, etc.)

### Medium-term
- [ ] Interactive evolution (human-in-the-loop scoring)
- [ ] Multi-objective optimization (pleasant + unusual + energetic)
- [ ] GAN-based evolution for more variety
- [ ] Real-time audio processing

### Long-term
- [ ] Diffusion models for audio generation
- [ ] Transformer-based latent space
- [ ] Web interface with live preview
- [ ] Integration with DAWs (VST plugin)

## References

**Theoretical Foundations:**
- Kingma & Welling (2014) - "Auto-Encoding Variational Bayes"
- Griffin & Lim (1984) - "Signal Estimation from Modified Short-Time Fourier Transform"
- Holland (1975) - "Adaptation in Natural and Artificial Systems" (Genetic Algorithms)

**Related Work:**
- MusicVAE (Google Magenta) - Hierarchical VAE for music
- WaveNet (DeepMind) - Neural audio synthesis
- DDSP (Google) - Differentiable Digital Signal Processing
- NSynth (Google) - Neural audio synthesis with WaveNet

**Libraries:**
- PyTorch - Deep learning framework
- librosa - Audio analysis and processing
- scipy - Scientific computing (FFT, signal processing)
- soundfile - Audio I/O

---

**Architecture designed for:** Artistic exploration, unusual sound generation, evolutionary creativity
