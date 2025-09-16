"""
Spectrum Generation Utilities

This module provides utility functions for batch generation, data export,
and dataset creation for Raman spectroscopy machine learning applications.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import h5py
import json
from typing import Dict, List, Tuple, Optional, Union
from datetime import datetime
import pickle
from tqdm import tqdm

from spectrum_generator import RamanSpectrumGenerator
from indian_pigment_generator import IndianPigmentGenerator


class SpectrumDatasetGenerator:
    """
    High-level dataset generator for creating training/validation datasets
    of clean Raman spectra for machine learning applications.
    """
    
    def __init__(self, wavenumber_range: Tuple[int, int] = (200, 2000),
                 resolution: float = 1.0, output_dir: str = "data/synthetic"):
        """
        Initialize the dataset generator.
        
        Args:
            wavenumber_range: Wavenumber range for spectra
            resolution: Spectral resolution in cm^-1
            output_dir: Directory to save generated datasets
        """
        self.wavenumber_range = wavenumber_range
        self.resolution = resolution
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize generators
        self.basic_generator = RamanSpectrumGenerator(wavenumber_range, resolution)
        self.pigment_generator = IndianPigmentGenerator(wavenumber_range, resolution)
        
        # Dataset metadata
        self.metadata = {
            'creation_date': datetime.now().isoformat(),
            'wavenumber_range': wavenumber_range,
            'resolution': resolution,
            'generator_version': '1.0'
        }
    
    def generate_pigment_dataset(self, n_samples_per_pigment: int = 100,
                                pigment_list: Optional[List[str]] = None,
                                purity_range: Tuple[float, float] = (0.7, 1.0),
                                weathering_range: Tuple[float, float] = (0.0, 0.4),
                                substrate_range: Tuple[float, float] = (0.05, 0.2)) -> Dict:
        """
        Generate a comprehensive dataset of Indian pigment spectra.
        
        Args:
            n_samples_per_pigment: Number of samples per pigment type
            pigment_list: List of pigments to include (None = all available)
            purity_range: Range of purity values to sample
            weathering_range: Range of weathering factors
            substrate_range: Range of substrate contributions
            
        Returns:
            Dictionary containing spectra, labels, and metadata
        """
        if pigment_list is None:
            pigment_list = list(self.pigment_generator.pigment_database.keys())
        
        all_spectra = []
        all_labels = []
        all_metadata = []
        
        print(f"Generating {n_samples_per_pigment} samples for each of {len(pigment_list)} pigments...")
        
        for pigment_idx, pigment_name in enumerate(tqdm(pigment_list, desc="Pigments")):
            for sample_idx in tqdm(range(n_samples_per_pigment), 
                                 desc=f"Samples for {pigment_name}", leave=False):
                
                # Random parameters
                purity = np.random.uniform(*purity_range)
                weathering = np.random.uniform(*weathering_range)
                substrate = np.random.uniform(*substrate_range)
                
                # Generate spectrum
                spectrum_data = self.pigment_generator.generate_pigment_spectrum(
                    pigment_name=pigment_name,
                    purity=purity,
                    weathering_factor=weathering,
                    substrate_contribution=substrate,
                    random_seed=None  # Allow true randomness
                )
                
                # Store data
                all_spectra.append(spectrum_data['intensities'])
                all_labels.append(pigment_idx)
                all_metadata.append({
                    'pigment_name': pigment_name,
                    'pigment_index': pigment_idx,
                    'sample_index': sample_idx,
                    'purity': purity,
                    'weathering_factor': weathering,
                    'substrate_contribution': substrate,
                    'chemical_formula': spectrum_data['metadata']['chemical_formula']
                })
        
        # Convert to arrays
        spectra_array = np.array(all_spectra)
        labels_array = np.array(all_labels)
        
        dataset = {
            'spectra': spectra_array,
            'labels': labels_array,
            'label_names': pigment_list,
            'wavenumbers': self.pigment_generator.wavenumbers,
            'metadata': all_metadata,
            'dataset_info': {
                'n_samples_per_pigment': n_samples_per_pigment,
                'total_samples': len(all_spectra),
                'n_pigments': len(pigment_list),
                'purity_range': purity_range,
                'weathering_range': weathering_range,
                'substrate_range': substrate_range
            }
        }
        
        return dataset
    
    def generate_mixed_pigment_dataset(self, n_samples: int = 500,
                                     max_components: int = 3) -> Dict:
        """
        Generate dataset of mixed pigment spectra.
        
        Args:
            n_samples: Total number of mixed samples to generate
            max_components: Maximum number of pigments in a mixture
            
        Returns:
            Dictionary containing mixed spectra and composition data
        """
        pigment_names = list(self.pigment_generator.pigment_database.keys())
        
        all_spectra = []
        all_compositions = []
        all_metadata = []
        
        print(f"Generating {n_samples} mixed pigment samples...")
        
        for sample_idx in tqdm(range(n_samples)):
            # Randomly select number of components
            n_components = np.random.randint(2, max_components + 1)
            
            # Randomly select pigments
            selected_pigments = np.random.choice(
                pigment_names, size=n_components, replace=False
            ).tolist()
            
            # Generate random mixing ratios
            ratios = np.random.exponential(1.0, n_components)
            ratios = ratios / ratios.sum()  # Normalize
            
            pigment_ratios = dict(zip(selected_pigments, ratios))
            
            # Generate mixed spectrum
            spectrum_data = self.pigment_generator.generate_mixed_pigment_spectrum(
                pigment_ratios=pigment_ratios,
                purity=np.random.uniform(0.7, 1.0),
                weathering_factor=np.random.uniform(0.0, 0.3),
                substrate_contribution=np.random.uniform(0.05, 0.15)
            )
            
            # Create composition vector
            composition_vector = np.zeros(len(pigment_names))
            for pigment_name, ratio in pigment_ratios.items():
                idx = pigment_names.index(pigment_name)
                composition_vector[idx] = ratio
            
            all_spectra.append(spectrum_data['intensities'])
            all_compositions.append(composition_vector)
            all_metadata.append({
                'sample_index': sample_idx,
                'n_components': n_components,
                'component_names': selected_pigments,
                'mixing_ratios': pigment_ratios
            })
        
        dataset = {
            'spectra': np.array(all_spectra),
            'compositions': np.array(all_compositions),
            'composition_names': pigment_names,
            'wavenumbers': self.pigment_generator.wavenumbers,
            'metadata': all_metadata,
            'dataset_info': {
                'n_samples': n_samples,
                'max_components': max_components,
                'dataset_type': 'mixed_pigments'
            }
        }
        
        return dataset
    
    def save_dataset_hdf5(self, dataset: Dict, filename: str, 
                         compression: str = 'gzip'):
        """
        Save dataset to HDF5 format for efficient storage and loading.
        
        Args:
            dataset: Dataset dictionary from generate_*_dataset methods
            filename: Output filename (will add .h5 extension if missing)
            compression: HDF5 compression method
        """
        filepath = self.output_dir / filename
        if not str(filepath).endswith('.h5'):
            filepath = filepath.with_suffix('.h5')
        
        print(f"Saving dataset to {filepath}...")
        
        with h5py.File(filepath, 'w') as f:
            # Save main data arrays
            f.create_dataset('spectra', data=dataset['spectra'], 
                           compression=compression)
            f.create_dataset('wavenumbers', data=dataset['wavenumbers'])
            
            # Save labels if present
            if 'labels' in dataset:
                f.create_dataset('labels', data=dataset['labels'])
                # Save label names as string dataset
                label_names = [s.encode() for s in dataset['label_names']]
                f.create_dataset('label_names', data=label_names)
            
            # Save compositions if present
            if 'compositions' in dataset:
                f.create_dataset('compositions', data=dataset['compositions'])
                comp_names = [s.encode() for s in dataset['composition_names']]
                f.create_dataset('composition_names', data=comp_names)
            
            # Save metadata as JSON string
            metadata_group = f.create_group('metadata')
            
            # Convert metadata to JSON strings
            if 'metadata' in dataset:
                metadata_json = json.dumps(dataset['metadata'])
                metadata_group.create_dataset('sample_metadata', 
                                            data=metadata_json.encode())
            
            if 'dataset_info' in dataset:
                dataset_info_json = json.dumps(dataset['dataset_info'])
                metadata_group.create_dataset('dataset_info', 
                                            data=dataset_info_json.encode())
            
            # Save generator metadata
            generator_metadata_json = json.dumps(self.metadata)
            metadata_group.create_dataset('generator_metadata', 
                                        data=generator_metadata_json.encode())
        
        print(f"Dataset saved successfully: {dataset['spectra'].shape[0]} samples")
    
    def save_dataset_csv(self, dataset: Dict, filename: str):
        """
        Save dataset to CSV format for easy inspection and analysis.
        
        Args:
            dataset: Dataset dictionary
            filename: Output filename
        """
        filepath = self.output_dir / filename
        if not str(filepath).endswith('.csv'):
            filepath = filepath.with_suffix('.csv')
        
        # Create DataFrame
        spectra_df = pd.DataFrame(
            dataset['spectra'], 
            columns=[f"wn_{wn:.1f}" for wn in dataset['wavenumbers']]
        )
        
        # Add labels if present
        if 'labels' in dataset:
            spectra_df['label'] = dataset['labels']
            spectra_df['pigment_name'] = [
                dataset['label_names'][label] for label in dataset['labels']
            ]
        
        # Add metadata columns
        if 'metadata' in dataset:
            for key in dataset['metadata'][0].keys():
                if key not in ['chemical_formula']:  # Skip complex nested data
                    spectra_df[key] = [meta[key] for meta in dataset['metadata']]
        
        spectra_df.to_csv(filepath, index=False)
        print(f"Dataset saved to CSV: {filepath}")
    
    def load_dataset_hdf5(self, filename: str) -> Dict:
        """
        Load dataset from HDF5 file.
        
        Args:
            filename: HDF5 file path
            
        Returns:
            Dataset dictionary
        """
        filepath = self.output_dir / filename
        if not str(filepath).endswith('.h5'):
            filepath = filepath.with_suffix('.h5')
        
        dataset = {}
        
        with h5py.File(filepath, 'r') as f:
            # Load main arrays
            dataset['spectra'] = f['spectra'][:]
            dataset['wavenumbers'] = f['wavenumbers'][:]
            
            # Load labels if present
            if 'labels' in f:
                dataset['labels'] = f['labels'][:]
                dataset['label_names'] = [
                    name.decode() for name in f['label_names'][:]
                ]
            
            # Load compositions if present
            if 'compositions' in f:
                dataset['compositions'] = f['compositions'][:]
                dataset['composition_names'] = [
                    name.decode() for name in f['composition_names'][:]
                ]
            
            # Load metadata
            if 'metadata' in f:
                if 'sample_metadata' in f['metadata']:
                    metadata_json = f['metadata']['sample_metadata'][()].decode()
                    dataset['metadata'] = json.loads(metadata_json)
                
                if 'dataset_info' in f['metadata']:
                    dataset_info_json = f['metadata']['dataset_info'][()].decode()
                    dataset['dataset_info'] = json.loads(dataset_info_json)
        
        return dataset
    
    def create_train_val_split(self, dataset: Dict, 
                              val_fraction: float = 0.2,
                              stratify: bool = True,
                              random_seed: int = 42) -> Tuple[Dict, Dict]:
        """
        Split dataset into training and validation sets.
        
        Args:
            dataset: Full dataset dictionary
            val_fraction: Fraction of data for validation
            stratify: Whether to maintain label distribution in splits
            random_seed: Random seed for reproducibility
            
        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        np.random.seed(random_seed)
        n_samples = dataset['spectra'].shape[0]
        indices = np.arange(n_samples)
        
        if stratify and 'labels' in dataset:
            # Stratified split
            unique_labels = np.unique(dataset['labels'])
            train_indices = []
            val_indices = []
            
            for label in unique_labels:
                label_indices = indices[dataset['labels'] == label]
                np.random.shuffle(label_indices)
                
                n_val = int(len(label_indices) * val_fraction)
                val_indices.extend(label_indices[:n_val])
                train_indices.extend(label_indices[n_val:])
            
            train_indices = np.array(train_indices)
            val_indices = np.array(val_indices)
        else:
            # Random split
            np.random.shuffle(indices)
            n_val = int(n_samples * val_fraction)
            val_indices = indices[:n_val]
            train_indices = indices[n_val:]
        
        # Create split datasets
        train_dataset = self._create_subset(dataset, train_indices)
        val_dataset = self._create_subset(dataset, val_indices)
        
        # Add split information
        train_dataset['split_info'] = {
            'split_type': 'train',
            'n_samples': len(train_indices),
            'fraction': 1 - val_fraction
        }
        val_dataset['split_info'] = {
            'split_type': 'validation',
            'n_samples': len(val_indices),
            'fraction': val_fraction
        }
        
        return train_dataset, val_dataset
    
    def _create_subset(self, dataset: Dict, indices: np.ndarray) -> Dict:
        """Create a subset of the dataset using given indices."""
        subset = {}
        
        # Copy arrays with indexing
        subset['spectra'] = dataset['spectra'][indices]
        subset['wavenumbers'] = dataset['wavenumbers']  # Same for all
        
        if 'labels' in dataset:
            subset['labels'] = dataset['labels'][indices]
            subset['label_names'] = dataset['label_names']
        
        if 'compositions' in dataset:
            subset['compositions'] = dataset['compositions'][indices]
            subset['composition_names'] = dataset['composition_names']
        
        # Subset metadata
        if 'metadata' in dataset:
            subset['metadata'] = [dataset['metadata'][i] for i in indices]
        
        # Copy dataset info
        if 'dataset_info' in dataset:
            subset['dataset_info'] = dataset['dataset_info'].copy()
        
        return subset
    
    def visualize_dataset(self, dataset: Dict, max_samples: int = 20,
                         figsize: Tuple[int, int] = (15, 10)):
        """
        Create visualization of the dataset.
        
        Args:
            dataset: Dataset dictionary
            max_samples: Maximum number of samples to plot
            figsize: Figure size for plots
        """
        n_samples = min(max_samples, dataset['spectra'].shape[0])
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Plot 1: Sample spectra
        ax = axes[0, 0]
        for i in range(n_samples):
            spectrum = dataset['spectra'][i]
            normalized = spectrum / np.max(spectrum)  # Normalize for visibility
            
            if 'labels' in dataset:
                label = dataset['label_names'][dataset['labels'][i]]
                alpha = 0.7
            else:
                label = f'Sample {i}'
                alpha = 0.5
            
            ax.plot(dataset['wavenumbers'], normalized + i * 0.2, 
                   alpha=alpha, label=label if i < 10 else "")
        
        ax.set_xlabel('Wavenumber (cm⁻¹)')
        ax.set_ylabel('Normalized Intensity (offset)')
        ax.set_title(f'Sample Spectra (first {n_samples})')
        if n_samples <= 10:
            ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Average spectra by class
        if 'labels' in dataset:
            ax = axes[0, 1]
            unique_labels = np.unique(dataset['labels'])
            colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
            
            for i, label_idx in enumerate(unique_labels):
                mask = dataset['labels'] == label_idx
                avg_spectrum = np.mean(dataset['spectra'][mask], axis=0)
                std_spectrum = np.std(dataset['spectra'][mask], axis=0)
                
                label_name = dataset['label_names'][label_idx]
                ax.plot(dataset['wavenumbers'], avg_spectrum, 
                       color=colors[i], linewidth=2, label=label_name)
                ax.fill_between(dataset['wavenumbers'], 
                               avg_spectrum - std_spectrum,
                               avg_spectrum + std_spectrum,
                               color=colors[i], alpha=0.2)
            
            ax.set_xlabel('Wavenumber (cm⁻¹)')
            ax.set_ylabel('Intensity (a.u.)')
            ax.set_title('Average Spectra by Class')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Plot 3: Label distribution
        if 'labels' in dataset:
            ax = axes[1, 0]
            unique_labels, counts = np.unique(dataset['labels'], return_counts=True)
            label_names = [dataset['label_names'][i] for i in unique_labels]
            
            bars = ax.bar(range(len(unique_labels)), counts, 
                         color=plt.cm.Set1(np.linspace(0, 1, len(unique_labels))))
            ax.set_xlabel('Pigment Type')
            ax.set_ylabel('Number of Samples')
            ax.set_title('Sample Distribution by Pigment')
            ax.set_xticks(range(len(unique_labels)))
            ax.set_xticklabels(label_names, rotation=45, ha='right')
            
            # Add count labels on bars
            for bar, count in zip(bars, counts):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       str(count), ha='center', va='bottom')
        
        # Plot 4: Dataset statistics
        ax = axes[1, 1]
        
        # Intensity statistics
        mean_intensities = np.mean(dataset['spectra'], axis=1)
        max_intensities = np.max(dataset['spectra'], axis=1)
        
        ax.hist2d(mean_intensities, max_intensities, bins=20, alpha=0.7)
        ax.set_xlabel('Mean Intensity')
        ax.set_ylabel('Max Intensity')
        ax.set_title('Intensity Distribution')
        
        plt.tight_layout()
        plt.show()


def create_comprehensive_dataset():
    """Create a comprehensive dataset with both pure and mixed pigments."""
    generator = SpectrumDatasetGenerator(
        wavenumber_range=(200, 1800),
        resolution=1.0,
        output_dir="data/synthetic"
    )
    
    print("Creating comprehensive Raman spectrum dataset...")
    
    # Pure pigment dataset
    print("\n1. Generating pure pigment dataset...")
    pure_dataset = generator.generate_pigment_dataset(
        n_samples_per_pigment=200,
        purity_range=(0.6, 1.0),
        weathering_range=(0.0, 0.5),
        substrate_range=(0.05, 0.25)
    )
    
    # Mixed pigment dataset  
    print("\n2. Generating mixed pigment dataset...")
    mixed_dataset = generator.generate_mixed_pigment_dataset(
        n_samples=1000,
        max_components=3
    )
    
    # Save datasets
    print("\n3. Saving datasets...")
    generator.save_dataset_hdf5(pure_dataset, "pure_pigments_dataset.h5")
    generator.save_dataset_hdf5(mixed_dataset, "mixed_pigments_dataset.h5")
    
    # Create train/validation splits
    print("\n4. Creating train/validation splits...")
    train_pure, val_pure = generator.create_train_val_split(pure_dataset, val_fraction=0.2)
    train_mixed, val_mixed = generator.create_train_val_split(mixed_dataset, val_fraction=0.2)
    
    # Save splits
    generator.save_dataset_hdf5(train_pure, "pure_pigments_train.h5")
    generator.save_dataset_hdf5(val_pure, "pure_pigments_val.h5")
    generator.save_dataset_hdf5(train_mixed, "mixed_pigments_train.h5")
    generator.save_dataset_hdf5(val_mixed, "mixed_pigments_val.h5")
    
    print("\nDataset creation complete!")
    print(f"Pure pigment samples: {pure_dataset['spectra'].shape[0]}")
    print(f"Mixed pigment samples: {mixed_dataset['spectra'].shape[0]}")
    
    return generator, pure_dataset, mixed_dataset


if __name__ == "__main__":
    # Create comprehensive dataset
    generator, pure_dataset, mixed_dataset = create_comprehensive_dataset()
    
    # Visualize datasets
    print("\nVisualizing pure pigment dataset...")
    generator.visualize_dataset(pure_dataset)
    
    print("\nVisualizing mixed pigment dataset...")
    generator.visualize_dataset(mixed_dataset)