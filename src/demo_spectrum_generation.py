"""
Raman Spectrum Generation Demo

This script demonstrates how to use the spectrum generation tools
to create synthetic datasets for Indian rock art pigment analysis.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Import our spectrum generation modules
from spectrum_generator import RamanSpectrumGenerator
from indian_pigment_generator import IndianPigmentGenerator
from spectrum_utils import SpectrumDatasetGenerator
from config_loader import ConfigLoader

def demo_basic_spectrum():
    """Demonstrate basic spectrum generation."""
    print("\n=== Basic Spectrum Generation Demo ===")
    
    generator = RamanSpectrumGenerator(wavenumber_range=(200, 1800), resolution=1.0)
    
    # Create a simple spectrum with a few peaks
    peaks = [
        {'center': 300, 'intensity': 1000, 'width': 15, 'shape': 'gaussian'},
        {'center': 500, 'intensity': 800, 'width': 20, 'shape': 'voigt', 'eta': 0.4},
        {'center': 800, 'intensity': 1200, 'width': 18, 'shape': 'lorentzian'},
    ]
    
    baseline_params = {'baseline_type': 'polynomial', 'amplitude': 100, 'degree': 2}
    
    spectrum_data = generator.generate_clean_spectrum(peaks, baseline_params)
    
    # Apply instrument broadening and normalization
    spectrum_data['intensities'] = generator.add_instrument_broadening(
        spectrum_data['intensities'], resolution_fwhm=4.0
    )
    spectrum_data['intensities'] = generator.normalize_spectrum(
        spectrum_data['intensities'], method='max'
    )
    
    print(f"Generated spectrum with {len(spectrum_data['wavenumbers'])} points")
    print(f"Wavenumber range: {spectrum_data['wavenumbers'][0]:.1f} - {spectrum_data['wavenumbers'][-1]:.1f} cm⁻¹")
    print(f"Peak count: {len(peaks)}")
    
    return spectrum_data

def demo_indian_pigments():
    """Demonstrate Indian pigment spectrum generation."""
    print("\n=== Indian Pigment Spectra Demo ===")
    
    generator = IndianPigmentGenerator(wavenumber_range=(200, 1800), resolution=1.0)
    
    # Generate spectra for different pigments
    pigments_to_test = ['red_ochre', 'yellow_ochre', 'white_clay']
    results = {}
    
    for pigment in pigments_to_test:
        spectrum_data = generator.generate_pigment_spectrum(
            pigment_name=pigment,
            purity=0.85,
            weathering_factor=0.2,
            substrate_contribution=0.15,
            random_seed=42
        )
        results[pigment] = spectrum_data
        
        metadata = spectrum_data['metadata']
        print(f"\n{pigment}:")
        print(f"  Chemical formula: {metadata['chemical_formula']}")
        print(f"  Archaeological sites: {metadata['archaeological_context']}")
        print(f"  Max intensity: {np.max(spectrum_data['intensities']):.1f}")
        print(f"  Number of peaks: {len(spectrum_data['peak_params'])}")
    
    # Generate a mixed pigment spectrum
    mixed_spectrum = generator.generate_mixed_pigment_spectrum(
        pigment_ratios={'red_ochre': 0.6, 'yellow_ochre': 0.4},
        purity=0.8,
        weathering_factor=0.1
    )
    
    print(f"\nMixed spectrum (60% red ochre + 40% yellow ochre):")
    print(f"  Max intensity: {np.max(mixed_spectrum['intensities']):.1f}")
    print(f"  Components: {list(mixed_spectrum['mixing_ratios'].keys())}")
    
    return results, mixed_spectrum

def demo_dataset_generation():
    """Demonstrate dataset generation capabilities."""
    print("\n=== Dataset Generation Demo ===")
    
    # Create small dataset for demonstration
    generator = SpectrumDatasetGenerator(
        wavenumber_range=(200, 1000),  # Smaller range for faster processing
        resolution=2.0,  # Lower resolution for faster processing
        output_dir="data/demo"
    )
    
    # Generate small pigment dataset
    print("Generating pigment classification dataset...")
    pigment_dataset = generator.generate_pigment_dataset(
        n_samples_per_pigment=10,  # Small number for demo
        pigment_list=['red_ochre', 'yellow_ochre', 'white_clay'],
        purity_range=(0.7, 1.0),
        weathering_range=(0.0, 0.3),
        substrate_range=(0.05, 0.2)
    )
    
    print(f"Generated classification dataset:")
    print(f"  Shape: {pigment_dataset['spectra'].shape}")
    print(f"  Classes: {pigment_dataset['label_names']}")
    print(f"  Samples per class: {np.bincount(pigment_dataset['labels'])}")
    
    # Generate small mixed dataset
    print("\nGenerating mixed pigment dataset...")
    mixed_dataset = generator.generate_mixed_pigment_dataset(
        n_samples=20,  # Small number for demo
        max_components=3
    )
    
    print(f"Generated mixed dataset:")
    print(f"  Shape: {mixed_dataset['spectra'].shape}")
    print(f"  Composition dimensions: {mixed_dataset['compositions'].shape}")
    
    # Create train/validation split
    train_data, val_data = generator.create_train_val_split(
        pigment_dataset, val_fraction=0.3, stratify=True
    )
    
    print(f"\nTrain/validation split:")
    print(f"  Training: {train_data['spectra'].shape[0]} samples")
    print(f"  Validation: {val_data['spectra'].shape[0]} samples")
    
    return pigment_dataset, mixed_dataset

def demo_configuration():
    """Demonstrate configuration loading and usage."""
    print("\n=== Configuration Demo ===")
    
    loader = ConfigLoader()
    
    # Load and validate configuration
    is_valid, errors = loader.validate_config('spectrum_generation')
    if is_valid:
        print("✓ Configuration is valid")
    else:
        print("✗ Configuration has errors:")
        for error in errors:
            print(f"    {error}")
    
    # Show configuration summary
    print("\nConfiguration Summary:")
    print("-" * 30)
    summary = loader.get_config_summary('spectrum_generation')
    print(summary)
    
    # Show enabled pigments
    enabled_pigments = loader.get_enabled_pigments()
    print(f"\nEnabled pigments: {len(enabled_pigments)}")
    for pigment in enabled_pigments:
        config = loader.get_pigment_config(pigment)
        priority = config.get('priority', 'unknown')
        enabled = config.get('enabled', False)
        print(f"  - {pigment}: priority={priority}, enabled={enabled}")
    
    return loader

def plot_demo_results(basic_spectrum, pigment_spectra, mixed_spectrum):
    """Create visualization of demo results."""
    print("\n=== Creating Visualization ===")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Basic spectrum
    ax = axes[0, 0]
    ax.plot(basic_spectrum['wavenumbers'], basic_spectrum['intensities'], 'b-', linewidth=2)
    ax.set_xlabel('Wavenumber (cm⁻¹)')
    ax.set_ylabel('Normalized Intensity')
    ax.set_title('Basic Synthetic Spectrum')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Indian pigment comparison
    ax = axes[0, 1]
    colors = ['red', 'gold', 'lightgray']
    for i, (pigment_name, spectrum_data) in enumerate(pigment_spectra.items()):
        intensities = spectrum_data['intensities']
        normalized = intensities / np.max(intensities)  # Normalize for comparison
        ax.plot(spectrum_data['wavenumbers'], normalized + i * 0.5, 
               color=colors[i], linewidth=2, label=pigment_name.replace('_', ' ').title())
    
    ax.set_xlabel('Wavenumber (cm⁻¹)')
    ax.set_ylabel('Normalized Intensity (offset)')
    ax.set_title('Indian Rock Art Pigments')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Mixed spectrum components
    ax = axes[1, 0]
    ax.plot(mixed_spectrum['wavenumbers'], mixed_spectrum['intensities'], 
           'purple', linewidth=2, label='Mixed Spectrum')
    
    # Plot individual components
    for component_name, component_data in mixed_spectrum['individual_components'].items():
        ratio = component_data['ratio']
        ax.plot(mixed_spectrum['wavenumbers'], component_data['spectrum'], 
               '--', alpha=0.7, label=f'{component_name} ({ratio:.1%})')
    
    ax.set_xlabel('Wavenumber (cm⁻¹)')
    ax.set_ylabel('Intensity (a.u.)')
    ax.set_title('Mixed Pigment Spectrum')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Peak identification example
    ax = axes[1, 1]
    red_ochre = pigment_spectra['red_ochre']
    ax.plot(red_ochre['wavenumbers'], red_ochre['intensities'], 'r-', linewidth=2)
    
    # Mark characteristic peaks
    characteristic_peaks = [225, 247, 293, 412, 613]  # Hematite peaks
    for peak_pos in characteristic_peaks:
        # Find closest wavenumber
        idx = np.argmin(np.abs(red_ochre['wavenumbers'] - peak_pos))
        if idx < len(red_ochre['intensities']):
            ax.axvline(peak_pos, color='black', linestyle='--', alpha=0.7)
            ax.text(peak_pos, red_ochre['intensities'][idx] * 1.1, 
                   f'{peak_pos}', ha='center', fontsize=8)
    
    ax.set_xlabel('Wavenumber (cm⁻¹)')
    ax.set_ylabel('Intensity (a.u.)')
    ax.set_title('Red Ochre with Characteristic Peaks')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    output_dir = Path("data/demo")
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "demo_spectra.png", dpi=300, bbox_inches='tight')
    print(f"Saved visualization to {output_dir / 'demo_spectra.png'}")
    
    # Don't show plot in headless mode
    # plt.show()
    plt.close()

def main():
    """Run the complete demonstration."""
    print("🧪 Raman Spectrum Generation Demonstration")
    print("=" * 50)
    
    try:
        # 1. Basic spectrum generation
        basic_spectrum = demo_basic_spectrum()
        
        # 2. Indian pigment spectra
        pigment_spectra, mixed_spectrum = demo_indian_pigments()
        
        # 3. Dataset generation
        pigment_dataset, mixed_dataset = demo_dataset_generation()
        
        # 4. Configuration management
        config_loader = demo_configuration()
        
        # 5. Create visualization
        plot_demo_results(basic_spectrum, pigment_spectra, mixed_spectrum)
        
        print("\n" + "=" * 50)
        print("🎉 Demo completed successfully!")
        print("\nNext steps:")
        print("1. Run individual modules for detailed exploration")
        print("2. Modify config/spectrum_generation.yaml for custom parameters")
        print("3. Generate larger datasets using spectrum_utils.py")
        print("4. Add noise models for realistic training data")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = main()