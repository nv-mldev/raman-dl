"""
Indian Pigment Spectrum Generator

This module specializes in generating synthetic Raman spectra for pigments
commonly found in Indian rock art, including red ochre, yellow ochre, 
white clays, and carbon-based blacks.

Based on archaeological research from major Indian sites like Bhimbetka,
Daraki-Chattan, Edakkal Caves, and other heritage locations.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
from spectrum_generator import RamanSpectrumGenerator


@dataclass
class PigmentPeak:
    """Represents a characteristic Raman peak for a pigment."""
    position: float  # cm^-1
    relative_intensity: float  # 0-1 scale
    width_range: Tuple[float, float]  # FWHM range in cm^-1
    shape: str = 'gaussian'  # 'gaussian', 'lorentzian', 'voigt'
    variability: float = 2.0  # Position variability in cm^-1


class IndianPigmentGenerator(RamanSpectrumGenerator):
    """
    Specialized generator for Indian rock art pigments.
    
    This class contains detailed spectroscopic data for pigments commonly
    found in Indian archaeological sites, accounting for natural variations
    and environmental effects.
    """
    
    def __init__(self, wavenumber_range: Tuple[int, int] = (200, 2000), 
                 resolution: float = 1.0):
        super().__init__(wavenumber_range, resolution)
        self.pigment_database = self._initialize_pigment_database()
    
    def _initialize_pigment_database(self) -> Dict:
        """
        Initialize database of Indian rock art pigments with their characteristic peaks.
        
        Data compiled from archaeological studies and RRUFF database entries.
        """
        return {
            'red_ochre': {
                'name': 'Red Ochre (Hematite)',
                'chemical_formula': 'Fe2O3',
                'description': 'Primary red pigment in Indian rock art',
                'archaeological_sites': ['Bhimbetka', 'Daraki-Chattan', 'Hire Benkal'],
                'main_component': 'hematite',
                'peaks': [
                    PigmentPeak(225, 0.8, (12, 18)),
                    PigmentPeak(247, 0.6, (10, 15)),
                    PigmentPeak(293, 1.0, (15, 22)),  # Most intense peak
                    PigmentPeak(412, 0.9, (18, 25)),
                    PigmentPeak(613, 0.7, (20, 30))
                ],
                'impurity_peaks': [
                    PigmentPeak(670, 0.2, (15, 25)),  # Magnetite
                    PigmentPeak(465, 0.15, (8, 12)),   # Quartz substrate
                    PigmentPeak(1320, 0.1, (20, 40))  # Organic matter
                ],
                'baseline_params': {
                    'baseline_type': 'polynomial',
                    'amplitude': 80,
                    'degree': 2,
                    'fluorescence_strength': 0.3
                }
            },
            
            'yellow_ochre': {
                'name': 'Yellow Ochre (Goethite)',
                'chemical_formula': 'FeOOH',
                'description': 'Iron hydroxide, common yellow pigment',
                'archaeological_sites': ['Bhimbetka', 'Edakkal', 'Kupgal'],
                'main_component': 'goethite',
                'peaks': [
                    PigmentPeak(244, 0.6, (12, 18)),
                    PigmentPeak(299, 1.0, (15, 22)),
                    PigmentPeak(385, 0.8, (18, 25)),
                    PigmentPeak(479, 0.4, (20, 30)),
                    PigmentPeak(685, 0.3, (25, 35))
                ],
                'impurity_peaks': [
                    PigmentPeak(225, 0.2, (15, 20)),  # Hematite transformation
                    PigmentPeak(431, 0.15, (10, 15)), # Kaolinite
                    PigmentPeak(3140, 0.3, (40, 60)) # OH stretching
                ],
                'baseline_params': {
                    'baseline_type': 'exponential',
                    'amplitude': 120,
                    'decay': 1.5,
                    'fluorescence_strength': 0.4
                }
            },
            
            'white_clay': {
                'name': 'White Clay (Kaolinite)',
                'chemical_formula': 'Al2Si2O5(OH)4',
                'description': 'Primary white pigment and binder',
                'archaeological_sites': ['All major sites'],
                'main_component': 'kaolinite',
                'peaks': [
                    PigmentPeak(431, 0.8, (8, 12)),
                    PigmentPeak(695, 1.0, (10, 15)),
                    PigmentPeak(913, 0.6, (12, 18)),
                    PigmentPeak(1004, 0.4, (15, 20))
                ],
                'impurity_peaks': [
                    PigmentPeak(465, 0.3, (8, 12)),   # Quartz
                    PigmentPeak(1084, 0.2, (15, 20)), # Quartz
                    PigmentPeak(3620, 0.5, (20, 30))  # OH stretching
                ],
                'baseline_params': {
                    'baseline_type': 'linear',
                    'amplitude': 60,
                    'slope': -0.2,
                    'fluorescence_strength': 0.1
                }
            },
            
            'charcoal_black': {
                'name': 'Charcoal Black (Carbon)',
                'chemical_formula': 'C',
                'description': 'Organic carbon from burnt wood',
                'archaeological_sites': ['Bhimbetka', 'Daraki-Chattan'],
                'main_component': 'carbon',
                'peaks': [
                    PigmentPeak(1350, 1.0, (40, 80), 'voigt'),  # D band
                    PigmentPeak(1580, 0.8, (30, 60), 'voigt')   # G band
                ],
                'impurity_peaks': [
                    PigmentPeak(2700, 0.3, (50, 100)), # 2D band
                    PigmentPeak(2940, 0.2, (40, 80)),  # CH stretch
                    PigmentPeak(465, 0.1, (8, 12))     # Quartz substrate
                ],
                'baseline_params': {
                    'baseline_type': 'polynomial',
                    'amplitude': 200,
                    'degree': 1,
                    'fluorescence_strength': 0.8
                }
            },
            
            'manganese_purple': {
                'name': 'Manganese Purple (Pyrolusite)',
                'chemical_formula': 'MnO2',
                'description': 'Rare purple/black pigment',
                'archaeological_sites': ['Limited sites'],
                'main_component': 'pyrolusite',
                'peaks': [
                    PigmentPeak(290, 0.6, (15, 25)),
                    PigmentPeak(385, 0.4, (18, 28)),
                    PigmentPeak(575, 1.0, (20, 30)),
                    PigmentPeak(635, 0.8, (25, 35))
                ],
                'impurity_peaks': [
                    PigmentPeak(465, 0.2, (8, 12)),   # Quartz
                    PigmentPeak(670, 0.1, (15, 25))  # Iron oxides
                ],
                'baseline_params': {
                    'baseline_type': 'polynomial',
                    'amplitude': 100,
                    'degree': 2,
                    'fluorescence_strength': 0.2
                }
            }
        }
    
    def generate_pigment_spectrum(self, pigment_name: str, 
                                 purity: float = 1.0,
                                 weathering_factor: float = 0.0,
                                 substrate_contribution: float = 0.1,
                                 random_seed: Optional[int] = None) -> Dict:
        """
        Generate a realistic spectrum for a specific Indian pigment.
        
        Args:
            pigment_name: Name of pigment from database
            purity: Purity level (0-1), affects relative peak intensities
            weathering_factor: Weathering level (0-1), adds degradation effects
            substrate_contribution: Rock substrate contribution (0-1)
            random_seed: Seed for reproducible random variations
            
        Returns:
            Dictionary with spectrum data and metadata
        """
        if random_seed is not None:
            np.random.seed(random_seed)
        
        if pigment_name not in self.pigment_database:
            available = list(self.pigment_database.keys())
            raise ValueError(f"Unknown pigment: {pigment_name}. Available: {available}")
        
        pigment_data = self.pigment_database[pigment_name]
        
        # Build peak list with variations
        peak_list = []
        
        # Main pigment peaks
        for peak in pigment_data['peaks']:
            # Add position variability
            center = peak.position + np.random.uniform(-peak.variability, peak.variability)
            
            # Intensity affected by purity and weathering
            base_intensity = peak.relative_intensity * 1000  # Scale up
            intensity = base_intensity * purity * (1 - 0.3 * weathering_factor)
            
            # Width affected by weathering (broader peaks)
            width_min, width_max = peak.width_range
            width = np.random.uniform(width_min, width_max)
            width *= (1 + 0.5 * weathering_factor)  # Weathering broadens peaks
            
            peak_dict = {
                'center': center,
                'intensity': intensity,
                'width': width,
                'shape': peak.shape
            }
            
            # Add voigt eta parameter if needed
            if peak.shape == 'voigt':
                peak_dict['eta'] = np.random.uniform(0.3, 0.7)
            
            peak_list.append(peak_dict)
        
        # Add impurity peaks based on purity
        impurity_strength = (1 - purity) + 0.2 * weathering_factor
        for peak in pigment_data['impurity_peaks']:
            if np.random.random() < impurity_strength:
                center = peak.position + np.random.uniform(-peak.variability, peak.variability)
                intensity = peak.relative_intensity * 1000 * impurity_strength
                width_min, width_max = peak.width_range
                width = np.random.uniform(width_min, width_max)
                
                peak_list.append({
                    'center': center,
                    'intensity': intensity,
                    'width': width,
                    'shape': peak.shape
                })
        
        # Add substrate peaks
        if substrate_contribution > 0:
            substrate_peaks = self._get_substrate_peaks(substrate_contribution)
            peak_list.extend(substrate_peaks)
        
        # Modify baseline parameters for weathering
        baseline_params = pigment_data['baseline_params'].copy()
        if weathering_factor > 0:
            baseline_params['amplitude'] *= (1 + weathering_factor)
            if 'fluorescence_strength' in baseline_params:
                baseline_params['fluorescence_strength'] *= (1 + 2 * weathering_factor)
        
        # Generate spectrum
        spectrum_data = self.generate_clean_spectrum(peak_list, baseline_params)
        
        # Add weathering effects
        if weathering_factor > 0:
            spectrum_data = self._apply_weathering_effects(spectrum_data, weathering_factor)
        
        # Add metadata
        spectrum_data['metadata'] = {
            'pigment_name': pigment_name,
            'chemical_formula': pigment_data['chemical_formula'],
            'purity': purity,
            'weathering_factor': weathering_factor,
            'substrate_contribution': substrate_contribution,
            'archaeological_context': pigment_data['archaeological_sites']
        }
        
        return spectrum_data
    
    def _get_substrate_peaks(self, contribution: float) -> List[Dict]:
        """Generate typical rock substrate peaks."""
        substrate_peaks = [
            {'center': 465, 'intensity': 200 * contribution, 'width': 10, 'shape': 'gaussian'},  # Quartz
            {'center': 696, 'intensity': 150 * contribution, 'width': 12, 'shape': 'gaussian'},  # Quartz
            {'center': 1084, 'intensity': 180 * contribution, 'width': 15, 'shape': 'gaussian'}, # Quartz
            {'center': 1004, 'intensity': 100 * contribution, 'width': 18, 'shape': 'gaussian'}  # Feldspar
        ]
        return substrate_peaks
    
    def _apply_weathering_effects(self, spectrum_data: Dict, weathering_factor: float) -> Dict:
        """
        Apply weathering effects to the spectrum.
        
        Weathering causes:
        - Peak broadening
        - Baseline increase (fluorescence)
        - Peak position shifts
        - New hydration peaks
        """
        # Add hydration peaks from monsoon weathering
        if weathering_factor > 0.3:
            # OH stretching region (if in range)
            oh_center = 3200 + np.random.uniform(-50, 50)
            if oh_center <= self.wavenumber_max:
                oh_peak = self.gaussian_peak(
                    oh_center, 
                    300 * weathering_factor, 
                    80 + np.random.uniform(-20, 20)
                )
                spectrum_data['intensities'] += oh_peak
        
        # Increase fluorescence background
        extra_fluorescence = weathering_factor * 100 * np.exp(
            -0.5 * (self.wavenumbers - self.wavenumber_min) / 500
        )
        spectrum_data['intensities'] += extra_fluorescence
        
        return spectrum_data
    
    def generate_mixed_pigment_spectrum(self, pigment_ratios: Dict[str, float],
                                       **kwargs) -> Dict:
        """
        Generate spectrum for a mixture of pigments.
        
        Args:
            pigment_ratios: Dictionary mapping pigment names to mixing ratios
            **kwargs: Parameters passed to generate_pigment_spectrum
            
        Returns:
            Combined spectrum with mixing metadata
        """
        # Normalize ratios
        total_ratio = sum(pigment_ratios.values())
        normalized_ratios = {k: v/total_ratio for k, v in pigment_ratios.items()}
        
        # Generate individual spectra
        individual_spectra = {}
        combined_spectrum = np.zeros_like(self.wavenumbers)
        combined_baseline = np.zeros_like(self.wavenumbers)
        
        for pigment_name, ratio in normalized_ratios.items():
            spectrum_data = self.generate_pigment_spectrum(pigment_name, **kwargs)
            
            # Scale by mixing ratio
            scaled_spectrum = spectrum_data['intensities'] * ratio
            scaled_baseline = spectrum_data['baseline'] * ratio
            
            combined_spectrum += scaled_spectrum
            combined_baseline += scaled_baseline
            
            individual_spectra[pigment_name] = {
                'spectrum': scaled_spectrum,
                'ratio': ratio
            }
        
        return {
            'wavenumbers': self.wavenumbers,
            'intensities': combined_spectrum,
            'baseline': combined_baseline,
            'individual_components': individual_spectra,
            'mixing_ratios': normalized_ratios,
            'metadata': {
                'spectrum_type': 'pigment_mixture',
                'components': list(pigment_ratios.keys())
            }
        }
    
    def save_pigment_database(self, filename: str):
        """Save the pigment database to a JSON file."""
        # Convert dataclass objects to dictionaries for JSON serialization
        json_db = {}
        for pigment_name, data in self.pigment_database.items():
            json_data = data.copy()
            
            # Convert PigmentPeak objects to dictionaries
            json_data['peaks'] = [
                {
                    'position': peak.position,
                    'relative_intensity': peak.relative_intensity,
                    'width_range': peak.width_range,
                    'shape': peak.shape,
                    'variability': peak.variability
                }
                for peak in data['peaks']
            ]
            
            json_data['impurity_peaks'] = [
                {
                    'position': peak.position,
                    'relative_intensity': peak.relative_intensity,
                    'width_range': peak.width_range,
                    'shape': peak.shape,
                    'variability': peak.variability
                }
                for peak in data['impurity_peaks']
            ]
            
            json_db[pigment_name] = json_data
        
        with open(filename, 'w') as f:
            json.dump(json_db, f, indent=2)
    
    def plot_pigment_comparison(self, pigment_names: List[str], **kwargs):
        """
        Plot multiple pigment spectra for comparison.
        
        Args:
            pigment_names: List of pigment names to compare
            **kwargs: Parameters for spectrum generation
        """
        plt.figure(figsize=(15, 10))
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(pigment_names)))
        
        for i, pigment_name in enumerate(pigment_names):
            spectrum_data = self.generate_pigment_spectrum(pigment_name, **kwargs)
            
            # Normalize for comparison
            normalized = self.normalize_spectrum(spectrum_data['intensities'], method='max')
            
            plt.plot(spectrum_data['wavenumbers'], normalized + i * 0.5, 
                    color=colors[i], linewidth=2, 
                    label=f"{self.pigment_database[pigment_name]['name']}")
        
        plt.xlabel('Wavenumber (cm⁻¹)')
        plt.ylabel('Normalized Intensity (offset)')
        plt.title('Comparison of Indian Rock Art Pigments')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def create_example_pigment_spectra():
    """Create example spectra for all Indian pigments."""
    generator = IndianPigmentGenerator(wavenumber_range=(200, 1800))
    
    # Generate spectra for all pigments
    results = {}
    pigment_names = ['red_ochre', 'yellow_ochre', 'white_clay', 'charcoal_black']
    
    for pigment in pigment_names:
        results[pigment] = generator.generate_pigment_spectrum(
            pigment, 
            purity=0.85, 
            weathering_factor=0.2,
            random_seed=42
        )
    
    return generator, results


if __name__ == "__main__":
    # Create example spectra and plot comparison
    generator, results = create_example_pigment_spectra()
    
    # Plot comparison
    generator.plot_pigment_comparison(['red_ochre', 'yellow_ochre', 'white_clay'], 
                                     purity=0.9, weathering_factor=0.1)