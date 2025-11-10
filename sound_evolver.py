#!/usr/bin/env python3
"""
Neural Network-Based Sound Evolution System

Inspired by mlmidi approach, this system uses:
- Variational Autoencoder (VAE) for sound latent space representation
- Evolutionary algorithm for generating interesting variations
- Spectral analysis for pleasantness scoring
- Multi-sound merging with harmonic balancing

Architecture:
1. Encode audio into latent space using VAE
2. Apply evolutionary mutations in latent space
3. Score generations based on pleasantness metrics
4. Keep best generations and continue evolution
5. Decode back to audio (WAV/MP3)
"""

import numpy as np
import librosa
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from scipy import signal
from scipy.fft import fft, fftfreq
import json
import os
from pathlib import Path
from datetime import datetime
import argparse
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


class AudioVAE(nn.Module):
    """
    Variational Autoencoder for audio spectrograms.
    Learns compact latent representation of sounds.
    """

    def __init__(self, input_dim=513, latent_dim=128, hidden_dim=512):
        super(AudioVAE, self).__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        # Latent space
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()  # Output in [0, 1] range
        )

    def encode(self, x):
        """Encode audio to latent distribution."""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """Reparameterization trick for sampling."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """Decode latent vector to audio."""
        return self.decoder(z)

    def forward(self, x):
        """Forward pass through VAE."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


class SoundEvolver:
    """
    Main sound evolution system.
    Combines VAE with evolutionary algorithm for sound generation.
    """

    def __init__(self, sample_rate=22050, n_fft=1024, hop_length=512,
                 latent_dim=128, device='cpu'):
        self.sr = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.latent_dim = latent_dim
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # Initialize VAE
        self.vae = AudioVAE(
            input_dim=(n_fft // 2 + 1),
            latent_dim=latent_dim
        ).to(self.device)

        self.vae_trained = False

        print(f"Initialized SoundEvolver on {self.device}")
        print(f"Sample rate: {self.sr} Hz")
        print(f"FFT size: {self.n_fft}, Hop: {self.hop_length}")
        print(f"Latent dimension: {self.latent_dim}")

    def load_audio(self, filepath: str) -> Tuple[np.ndarray, int]:
        """Load audio file and resample to target sample rate."""
        print(f"Loading: {filepath}")
        audio, sr = librosa.load(filepath, sr=self.sr, mono=True)
        print(f"  Duration: {len(audio)/sr:.2f}s, Shape: {audio.shape}")
        return audio, sr

    def audio_to_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Convert audio to magnitude spectrogram."""
        # STFT
        stft = librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length)
        mag = np.abs(stft)

        # Normalize to [0, 1]
        mag = mag / (np.max(mag) + 1e-8)

        return mag

    def spectrogram_to_audio(self, mag_spec: np.ndarray, phase: np.ndarray = None) -> np.ndarray:
        """Convert magnitude spectrogram back to audio."""
        if phase is None:
            # Use Griffin-Lim algorithm for phase reconstruction
            audio = librosa.griffinlim(
                mag_spec,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_iter=32
            )
        else:
            # Use provided phase
            stft = mag_spec * np.exp(1j * phase)
            audio = librosa.istft(stft, hop_length=self.hop_length)

        return audio

    def train_vae(self, audio_files: List[str], epochs=50, batch_size=128):
        """Train VAE on provided audio files."""
        print("\n" + "="*60)
        print("Training VAE on audio data")
        print("="*60)

        # Load and process all audio files
        all_spectrograms = []

        for filepath in audio_files:
            audio, _ = self.load_audio(filepath)
            spec = self.audio_to_spectrogram(audio)

            # Transpose to (time, freq)
            spec_frames = spec.T
            all_spectrograms.append(spec_frames)

        # Concatenate all frames
        spectrograms = np.vstack(all_spectrograms)
        print(f"\nTotal spectrogram frames: {spectrograms.shape[0]}")

        # Convert to PyTorch tensors
        X = torch.FloatTensor(spectrograms).to(self.device)
        dataset = TensorDataset(X)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Optimizer
        optimizer = torch.optim.Adam(self.vae.parameters(), lr=1e-3)

        # Training loop
        self.vae.train()

        for epoch in range(epochs):
            total_loss = 0
            recon_loss_sum = 0
            kl_loss_sum = 0

            for batch_idx, (data,) in enumerate(dataloader):
                optimizer.zero_grad()

                # Forward pass
                recon, mu, logvar = self.vae(data)

                # Reconstruction loss (MSE)
                recon_loss = F.mse_loss(recon, data, reduction='sum')

                # KL divergence loss
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

                # Total loss (with KL annealing)
                beta = min(1.0, epoch / 20)  # Gradually increase KL weight
                loss = recon_loss + beta * kl_loss

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                recon_loss_sum += recon_loss.item()
                kl_loss_sum += kl_loss.item()

            avg_loss = total_loss / len(spectrograms)
            avg_recon = recon_loss_sum / len(spectrograms)
            avg_kl = kl_loss_sum / len(spectrograms)

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} "
                      f"(Recon: {avg_recon:.4f}, KL: {avg_kl:.4f})")

        self.vae_trained = True
        print("\nVAE training complete!")

    def encode_audio(self, audio: np.ndarray) -> torch.Tensor:
        """Encode audio to latent representation."""
        spec = self.audio_to_spectrogram(audio)
        spec_frames = torch.FloatTensor(spec.T).to(self.device)

        self.vae.eval()
        with torch.no_grad():
            mu, _ = self.vae.encode(spec_frames)

        # Average across time dimension for single latent vector
        latent = mu.mean(dim=0)

        return latent

    def decode_latent(self, latent: torch.Tensor, duration: float = 3.0) -> np.ndarray:
        """Decode latent vector back to audio."""
        # Expand latent to time dimension
        n_frames = int(duration * self.sr / self.hop_length)
        latent_expanded = latent.unsqueeze(0).repeat(n_frames, 1)

        self.vae.eval()
        with torch.no_grad():
            spec_frames = self.vae.decode(latent_expanded)

        # Convert to numpy and transpose
        spec = spec_frames.cpu().numpy().T

        # Convert spectrogram to audio
        audio = self.spectrogram_to_audio(spec)

        return audio

    def calculate_pleasantness(self, audio: np.ndarray) -> float:
        """
        Calculate pleasantness score based on spectral features.

        Metrics:
        - Spectral centroid (brightness)
        - Spectral flatness (tonality vs noise)
        - Zero-crossing rate (percussiveness)
        - Harmonic-to-noise ratio
        - Dynamic range
        """
        # Spectral centroid (prefer mid-range frequencies)
        centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sr)[0]
        centroid_score = 1.0 - np.abs(np.mean(centroid) - 2000) / 5000
        centroid_score = np.clip(centroid_score, 0, 1)

        # Spectral flatness (prefer tonal sounds)
        flatness = librosa.feature.spectral_flatness(y=audio)[0]
        flatness_score = 1.0 - np.mean(flatness)  # Lower flatness = more tonal

        # Zero-crossing rate (penalize too much)
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        zcr_score = 1.0 - np.clip(np.mean(zcr), 0, 1)

        # Harmonic-to-noise ratio
        try:
            harmonic, percussive = librosa.effects.hpss(audio)
            h_energy = np.sum(harmonic ** 2)
            p_energy = np.sum(percussive ** 2)
            hnr = h_energy / (p_energy + 1e-8)
            hnr_score = np.clip(hnr / 10, 0, 1)  # Normalize
        except:
            hnr_score = 0.5

        # Dynamic range (prefer moderate dynamics)
        rms = librosa.feature.rms(y=audio)[0]
        dynamic_range = np.max(rms) / (np.mean(rms) + 1e-8)
        dynamic_score = 1.0 - np.abs(np.log10(dynamic_range + 1e-8)) / 2
        dynamic_score = np.clip(dynamic_score, 0, 1)

        # Weighted combination
        pleasantness = (
            0.25 * centroid_score +
            0.30 * flatness_score +
            0.15 * zcr_score +
            0.20 * hnr_score +
            0.10 * dynamic_score
        )

        return float(pleasantness)

    def mutate_latent(self, latent: torch.Tensor, mutation_rate: float = 0.1) -> torch.Tensor:
        """Apply mutation to latent vector."""
        noise = torch.randn_like(latent) * mutation_rate
        mutated = latent + noise
        return mutated

    def crossover_latents(self, latent1: torch.Tensor, latent2: torch.Tensor,
                          alpha: float = 0.5) -> torch.Tensor:
        """Crossover two latent vectors."""
        return alpha * latent1 + (1 - alpha) * latent2

    def evolve_sound(self, audio: np.ndarray, generations: int = 10,
                     population_size: int = 20, mutation_rate: float = 0.1,
                     keep_best: int = 3) -> List[Tuple[np.ndarray, float, Dict]]:
        """
        Evolve sound through multiple generations using genetic algorithm.

        Returns list of (audio, score, metadata) tuples for best sounds.
        """
        print("\n" + "="*60)
        print("Starting Sound Evolution")
        print("="*60)
        print(f"Generations: {generations}")
        print(f"Population per generation: {population_size}")
        print(f"Mutation rate: {mutation_rate}")
        print(f"Keep best: {keep_best}")
        print()

        # Encode initial sound
        print("Encoding initial sound...")
        base_latent = self.encode_audio(audio)
        duration = len(audio) / self.sr

        # Track best sounds across all generations
        all_best_sounds = []

        # Initialize population
        population = [base_latent]

        for gen in range(generations):
            print(f"\nGeneration {gen+1}/{generations}")
            print("-" * 40)

            # Generate population through mutation
            new_population = []

            for i in range(population_size):
                if i < len(population):
                    # Mutate existing members
                    parent = population[i % len(population)]
                    child = self.mutate_latent(parent, mutation_rate)
                else:
                    # Crossover random pairs
                    parent1 = population[np.random.randint(len(population))]
                    parent2 = population[np.random.randint(len(population))]
                    child = self.crossover_latents(parent1, parent2)
                    child = self.mutate_latent(child, mutation_rate * 0.5)

                new_population.append(child)

            # Evaluate fitness
            fitness_scores = []

            for idx, latent in enumerate(new_population):
                # Decode to audio
                evolved_audio = self.decode_latent(latent, duration)

                # Calculate pleasantness
                score = self.calculate_pleasantness(evolved_audio)
                fitness_scores.append((idx, score, evolved_audio, latent))

            # Sort by fitness
            fitness_scores.sort(key=lambda x: x[1], reverse=True)

            # Report generation statistics
            scores = [s[1] for s in fitness_scores]
            print(f"  Best score: {scores[0]:.4f}")
            print(f"  Mean score: {np.mean(scores):.4f}")
            print(f"  Worst score: {scores[-1]:.4f}")

            # Keep best sounds from this generation
            for rank, (idx, score, evolved_audio, latent) in enumerate(fitness_scores[:keep_best]):
                metadata = {
                    'generation': gen + 1,
                    'rank': rank + 1,
                    'score': score,
                    'population_size': population_size,
                    'mutation_rate': mutation_rate
                }
                all_best_sounds.append((evolved_audio, score, metadata))

            # Select survivors for next generation (elitism + selection)
            n_elite = max(1, population_size // 5)
            population = [fitness_scores[i][3] for i in range(n_elite)]

        # Sort all best sounds by score
        all_best_sounds.sort(key=lambda x: x[1], reverse=True)

        print("\n" + "="*60)
        print("Evolution Complete!")
        print(f"Generated {len(all_best_sounds)} evolved sounds")
        print("="*60)

        return all_best_sounds

    def merge_sounds(self, audio_files: List[str], merge_method='average') -> np.ndarray:
        """
        Merge multiple audio files with harmonic balancing.

        Methods:
        - 'average': Simple averaging
        - 'harmonic': Emphasize harmonic components
        - 'blend': Smooth spectral blending
        """
        print("\n" + "="*60)
        print(f"Merging {len(audio_files)} sounds")
        print("="*60)

        audios = []
        max_len = 0

        # Load all audio files
        for filepath in audio_files:
            audio, _ = self.load_audio(filepath)
            audios.append(audio)
            max_len = max(max_len, len(audio))

        # Pad to same length
        for i in range(len(audios)):
            if len(audios[i]) < max_len:
                audios[i] = np.pad(audios[i], (0, max_len - len(audios[i])))

        # Convert to spectrograms
        specs = [self.audio_to_spectrogram(a) for a in audios]

        if merge_method == 'average':
            # Simple average
            merged_spec = np.mean(specs, axis=0)

        elif merge_method == 'harmonic':
            # Extract harmonic components and blend
            harmonics = []
            for audio in audios:
                harm, _ = librosa.effects.hpss(audio)
                harm_spec = self.audio_to_spectrogram(harm)
                harmonics.append(harm_spec)

            merged_spec = np.mean(harmonics, axis=0)

        elif merge_method == 'blend':
            # Weighted blending based on energy
            weights = []
            for spec in specs:
                energy = np.sum(spec ** 2)
                weights.append(energy)

            weights = np.array(weights)
            weights = weights / np.sum(weights)

            merged_spec = np.zeros_like(specs[0])
            for spec, weight in zip(specs, weights):
                merged_spec += spec * weight

        # Convert back to audio
        merged_audio = self.spectrogram_to_audio(merged_spec)

        # Apply gentle compression to smooth harsh peaks
        merged_audio = np.tanh(merged_audio * 2) / 2

        print(f"Merge complete - Method: {merge_method}")

        return merged_audio

    def save_audio(self, audio: np.ndarray, filepath: str, format='wav'):
        """Save audio to file."""
        audio = np.clip(audio, -1.0, 1.0)  # Clip to valid range

        if format == 'mp3':
            # Save as WAV first, then convert to MP3
            temp_wav = filepath.replace('.mp3', '_temp.wav')
            sf.write(temp_wav, audio, self.sr)

            # Convert with pydub or ffmpeg
            try:
                from pydub import AudioSegment
                sound = AudioSegment.from_wav(temp_wav)
                sound.export(filepath, format='mp3', bitrate='192k')
                os.remove(temp_wav)
            except:
                print(f"Warning: Could not convert to MP3. Saved as WAV instead.")
                filepath = filepath.replace('.mp3', '.wav')
                sf.write(filepath, audio, self.sr)
        else:
            sf.write(filepath, audio, self.sr)

        print(f"Saved: {filepath}")


def main():
    parser = argparse.ArgumentParser(
        description='Neural Network Sound Evolution System'
    )

    parser.add_argument(
        'input_files',
        nargs='+',
        help='Input audio file(s) - WAV or MP3'
    )

    parser.add_argument(
        '--output-dir',
        default='./evolved_sounds',
        help='Output directory (default: ./evolved_sounds)'
    )

    parser.add_argument(
        '--generations',
        type=int,
        default=10,
        help='Number of evolution generations (default: 10)'
    )

    parser.add_argument(
        '--population',
        type=int,
        default=20,
        help='Population size per generation (default: 20)'
    )

    parser.add_argument(
        '--keep-best',
        type=int,
        default=3,
        help='Best sounds to keep per generation (default: 3)'
    )

    parser.add_argument(
        '--mutation-rate',
        type=float,
        default=0.1,
        help='Mutation rate (default: 0.1)'
    )

    parser.add_argument(
        '--merge-method',
        choices=['average', 'harmonic', 'blend'],
        default='harmonic',
        help='Merge method for multiple inputs (default: harmonic)'
    )

    parser.add_argument(
        '--train-epochs',
        type=int,
        default=50,
        help='VAE training epochs (default: 50)'
    )

    parser.add_argument(
        '--format',
        choices=['wav', 'mp3'],
        default='wav',
        help='Output format (default: wav)'
    )

    parser.add_argument(
        '--device',
        choices=['cpu', 'cuda'],
        default='cpu',
        help='Computation device (default: cpu)'
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize evolver
    evolver = SoundEvolver(device=args.device)

    # Train VAE on input files
    evolver.train_vae(args.input_files, epochs=args.train_epochs)

    # Process input
    if len(args.input_files) == 1:
        # Single file - evolve directly
        audio, _ = evolver.load_audio(args.input_files[0])

    else:
        # Multiple files - merge first
        audio = evolver.merge_sounds(args.input_files, merge_method=args.merge_method)

        # Save merged file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        merged_path = output_dir / f'merged_{timestamp}.{args.format}'
        evolver.save_audio(audio, str(merged_path), format=args.format)

    # Evolve sound
    evolved_sounds = evolver.evolve_sound(
        audio,
        generations=args.generations,
        population_size=args.population,
        mutation_rate=args.mutation_rate,
        keep_best=args.keep_best
    )

    # Save best sounds
    print("\n" + "="*60)
    print("Saving Evolved Sounds")
    print("="*60)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    for idx, (evolved_audio, score, metadata) in enumerate(evolved_sounds[:10]):
        filename = f'evolved_{timestamp}_gen{metadata["generation"]}_rank{metadata["rank"]}_score{score:.3f}.{args.format}'
        filepath = output_dir / filename

        evolver.save_audio(evolved_audio, str(filepath), format=args.format)

        # Save metadata
        metadata_file = filepath.with_suffix('.json')
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

    print("\n" + "="*60)
    print("Complete!")
    print(f"Output directory: {output_dir}")
    print("="*60)


if __name__ == '__main__':
    main()
