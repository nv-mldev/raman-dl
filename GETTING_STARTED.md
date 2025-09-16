# Getting Started with Raman Spectrum Generation

This guide shows you how to use the newly created spectrum generation tools.

## 🚀 Quick Start

### 1. Run the Demo
```bash
python src/demo_spectrum_generation.py
```

This will:
- Generate example spectra for different Indian pigments
- Create small datasets for testing
- Save a visualization to `data/demo/demo_spectra.png`

### 2. Generate Basic Spectra

```python
from src.spectrum_generator import RamanSpectrumGenerator

# Initialize generator
generator = RamanSpectrumGenerator(wavenumber_range=(200, 1800), resolution=1.0)

# Define peaks
peaks = [
    {'center': 300, 'intensity': 1000, 'width': 15, 'shape': 'gaussian'},
    {'center': 500, 'intensity': 800, 'width': 20, 'shape': 'voigt', 'eta': 0.4}
]

# Generate spectrum
spectrum_data = generator.generate_clean_spectrum(peaks)
```

### 3. Generate Indian Pigment Spectra

```python
from src.indian_pigment_generator import IndianPigmentGenerator

# Initialize pigment generator
generator = IndianPigmentGenerator(wavenumber_range=(200, 1800))

# Generate red ochre spectrum
red_ochre = generator.generate_pigment_spectrum(
    pigment_name='red_ochre',
    purity=0.85,
    weathering_factor=0.2,
    substrate_contribution=0.15
)

# Generate mixed pigment spectrum
mixed = generator.generate_mixed_pigment_spectrum(
    pigment_ratios={'red_ochre': 0.6, 'yellow_ochre': 0.4}
)
```

### 4. Create Datasets for ML

```python
from src.spectrum_utils import SpectrumDatasetGenerator

# Initialize dataset generator
generator = SpectrumDatasetGenerator(
    wavenumber_range=(200, 2000),
    output_dir="data/synthetic"
)

# Generate classification dataset
dataset = generator.generate_pigment_dataset(
    n_samples_per_pigment=100,
    pigment_list=['red_ochre', 'yellow_ochre', 'white_clay']
)

# Save dataset
generator.save_dataset_hdf5(dataset, "my_dataset.h5")
```

### 5. Configure Parameters

Edit `config/spectrum_generation.yaml` to customize:
- Wavenumber ranges
- Number of samples
- Pigment parameters
- Environmental effects

```python
from src.config_loader import ConfigLoader

loader = ConfigLoader()
config = loader.get_spectrum_config()

# Get enabled pigments
enabled_pigments = loader.get_enabled_pigments()
print(f"Available pigments: {enabled_pigments}")
```

## 📊 Available Pigments

The system includes spectroscopic data for:

- **Red Ochre (Fe₂O₃)** - Hematite-based, most common red pigment
- **Yellow Ochre (FeOOH)** - Goethite-based, iron hydroxide
- **White Clay (Al₂Si₂O₅(OH)₄)** - Kaolinite, used as pigment and binder  
- **Charcoal Black (C)** - Carbon-based organic pigment
- **Manganese Purple (MnO₂)** - Pyrolusite, rare purple pigment

## 🔬 Key Features

- **Realistic Peak Shapes**: Gaussian, Lorentzian, and Voigt profiles
- **Environmental Effects**: Temperature, humidity, weathering simulation
- **Archaeological Accuracy**: Based on real Indian rock art sites
- **Flexible Configuration**: YAML-based parameter management
- **Multiple Output Formats**: HDF5, CSV, NumPy arrays

## 📁 Generated Files

After running the demo, you'll find:
- `data/demo/demo_spectra.png` - Visualization of example spectra
- Configuration files in `config/`
- Source code in `src/`

## 🔄 Next Steps

1. **Add Gaussian Noise**: Create noise models for training data
2. **Expand Datasets**: Generate larger datasets for deep learning
3. **Integrate with PyTorch**: Create data loaders for model training
4. **Add More Pigments**: Extend database with additional minerals

## 💡 Tips

- Start with small datasets (`n_samples_per_pigment=10`) for testing
- Use lower resolution (`resolution=2.0`) for faster generation
- Check `data/demo/demo_spectra.png` to visualize results
- Modify `config/spectrum_generation.yaml` for custom parameters