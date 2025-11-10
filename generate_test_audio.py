#!/usr/bin/env python3
"""
Generate test audio files for demonstrating sound evolution.
"""

import numpy as np
import soundfile as sf
from scipy import signal

def generate_test_sounds(output_dir='./'):
    """Generate various test audio files."""

    sr = 22050  # Sample rate
    duration = 3.0  # seconds
    t = np.linspace(0, duration, int(sr * duration))

    print("Generating test audio files...")

    # 1. Simple sine wave (440 Hz - A4)
    print("1. Sine wave (440 Hz)...")
    sine_wave = 0.5 * np.sin(2 * np.pi * 440 * t)
    sf.write(f'{output_dir}/test_sine.wav', sine_wave, sr)

    # 2. Harmonic series (musical chord)
    print("2. Harmonic chord...")
    fundamental = 220  # A3
    harmonic_chord = (
        0.4 * np.sin(2 * np.pi * fundamental * t) +  # Fundamental
        0.3 * np.sin(2 * np.pi * fundamental * 2 * t) +  # 2nd harmonic
        0.2 * np.sin(2 * np.pi * fundamental * 3 * t) +  # 3rd harmonic
        0.1 * np.sin(2 * np.pi * fundamental * 5 * t)    # 5th harmonic
    )
    sf.write(f'{output_dir}/test_chord.wav', harmonic_chord, sr)

    # 3. FM synthesis (bell-like sound)
    print("3. FM synthesis (bell)...")
    carrier_freq = 440
    mod_freq = 220
    mod_index = 5
    fm_sound = np.sin(2 * np.pi * carrier_freq * t +
                      mod_index * np.sin(2 * np.pi * mod_freq * t))
    # Apply envelope
    envelope = np.exp(-3 * t)
    fm_sound = 0.5 * fm_sound * envelope
    sf.write(f'{output_dir}/test_bell.wav', fm_sound, sr)

    # 4. Filtered noise (ambient texture)
    print("4. Filtered noise...")
    noise = np.random.randn(len(t))
    # Bandpass filter (200-2000 Hz)
    sos = signal.butter(4, [200, 2000], 'bandpass', fs=sr, output='sos')
    filtered_noise = signal.sosfilt(sos, noise)
    filtered_noise = 0.3 * filtered_noise / np.max(np.abs(filtered_noise))
    sf.write(f'{output_dir}/test_noise.wav', filtered_noise, sr)

    # 5. Sawtooth wave (synth-like)
    print("5. Sawtooth wave...")
    sawtooth = 0.3 * signal.sawtooth(2 * np.pi * 110 * t)
    sf.write(f'{output_dir}/test_sawtooth.wav', sawtooth, sr)

    # 6. Square wave (chiptune-like)
    print("6. Square wave...")
    square = 0.3 * signal.square(2 * np.pi * 330 * t)
    sf.write(f'{output_dir}/test_square.wav', square, sr)

    # 7. Chirp (frequency sweep)
    print("7. Chirp (sweep)...")
    chirp = 0.4 * signal.chirp(t, f0=200, f1=2000, t1=duration, method='linear')
    sf.write(f'{output_dir}/test_chirp.wav', chirp, sr)

    # 8. Complex pad sound (multiple harmonics with slow modulation)
    print("8. Pad sound...")
    pad = np.zeros_like(t)
    for i, freq in enumerate([220, 220*1.5, 220*2, 220*3, 220*4]):
        phase_mod = 0.1 * np.sin(2 * np.pi * 0.2 * t)  # Slow modulation
        pad += (0.2 / (i+1)) * np.sin(2 * np.pi * freq * t + phase_mod)
    sf.write(f'{output_dir}/test_pad.wav', pad, sr)

    print("\nTest files created:")
    print("  test_sine.wav - Pure tone")
    print("  test_chord.wav - Harmonic chord")
    print("  test_bell.wav - Bell-like FM sound")
    print("  test_noise.wav - Filtered noise texture")
    print("  test_sawtooth.wav - Synth sawtooth")
    print("  test_square.wav - Square wave")
    print("  test_chirp.wav - Frequency sweep")
    print("  test_pad.wav - Complex pad")
    print("\nTry:")
    print("  python3 sound_evolver.py test_sine.wav")
    print("  python3 sound_evolver.py test_chord.wav test_pad.wav")

if __name__ == '__main__':
    import sys
    output_dir = sys.argv[1] if len(sys.argv) > 1 else './'
    generate_test_sounds(output_dir)
