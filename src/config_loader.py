"""
Configuration Loader

Utility functions for loading and managing configuration files
for Raman spectrum generation.
"""

import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional
import os


class ConfigLoader:
    """
    Configuration loader and manager for Raman spectrum generation.
    """
    
    def __init__(self, config_dir: str = "config"):
        """
        Initialize the config loader.
        
        Args:
            config_dir: Directory containing configuration files
        """
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
        self._config_cache = {}
    
    def load_config(self, config_name: str, use_cache: bool = True) -> Dict[str, Any]:
        """
        Load configuration from YAML file.
        
        Args:
            config_name: Name of config file (with or without .yaml extension)
            use_cache: Whether to use cached config if available
            
        Returns:
            Configuration dictionary
        """
        # Add .yaml extension if not present
        if not config_name.endswith('.yaml'):
            config_name += '.yaml'
        
        # Check cache first
        if use_cache and config_name in self._config_cache:
            return self._config_cache[config_name]
        
        config_path = self.config_dir / config_name
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # Cache the config
            if use_cache:
                self._config_cache[config_name] = config
            
            return config
        
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing YAML config {config_path}: {e}")
    
    def save_config(self, config: Dict[str, Any], config_name: str):
        """
        Save configuration to YAML file.
        
        Args:
            config: Configuration dictionary to save
            config_name: Name of config file (with or without .yaml extension)
        """
        if not config_name.endswith('.yaml'):
            config_name += '.yaml'
        
        config_path = self.config_dir / config_name
        
        try:
            with open(config_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, indent=2)
            
            # Update cache
            self._config_cache[config_name] = config
            
        except Exception as e:
            raise IOError(f"Error saving config to {config_path}: {e}")
    
    def get_spectrum_config(self) -> Dict[str, Any]:
        """Get the default spectrum generation configuration."""
        return self.load_config('spectrum_generation')
    
    def get_pigment_config(self, pigment_name: str) -> Dict[str, Any]:
        """
        Get configuration for a specific pigment.
        
        Args:
            pigment_name: Name of the pigment
            
        Returns:
            Pigment-specific configuration
        """
        full_config = self.get_spectrum_config()
        
        if 'indian_pigments' not in full_config:
            raise KeyError("Indian pigments configuration not found")
        
        pigments_config = full_config['indian_pigments']['pigments']
        
        if pigment_name not in pigments_config:
            available = list(pigments_config.keys())
            raise KeyError(f"Pigment '{pigment_name}' not found. Available: {available}")
        
        return pigments_config[pigment_name]
    
    def get_enabled_pigments(self) -> list:
        """Get list of enabled pigments from configuration."""
        full_config = self.get_spectrum_config()
        pigments_config = full_config['indian_pigments']['pigments']
        
        enabled_pigments = []
        for pigment_name, pigment_config in pigments_config.items():
            if pigment_config.get('enabled', False):
                enabled_pigments.append(pigment_name)
        
        return enabled_pigments
    
    def update_config_value(self, config_name: str, key_path: str, value: Any):
        """
        Update a specific value in a configuration file.
        
        Args:
            config_name: Name of configuration file
            key_path: Dot-separated path to the configuration key (e.g., 'global.resolution')
            value: New value to set
        """
        config = self.load_config(config_name)
        
        # Navigate to the key location
        keys = key_path.split('.')
        current = config
        
        # Navigate to parent of target key
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        
        # Set the value
        current[keys[-1]] = value
        
        # Save the updated config
        self.save_config(config, config_name)
    
    def create_custom_config(self, base_config: str, custom_name: str, 
                           modifications: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a custom configuration based on an existing one.
        
        Args:
            base_config: Name of base configuration
            custom_name: Name for the new custom configuration
            modifications: Dictionary of modifications to apply
            
        Returns:
            Modified configuration dictionary
        """
        # Load base configuration
        config = self.load_config(base_config)
        
        # Apply modifications
        for key_path, value in modifications.items():
            keys = key_path.split('.')
            current = config
            
            # Navigate to parent
            for key in keys[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]
            
            # Set value
            current[keys[-1]] = value
        
        # Save custom configuration
        self.save_config(config, custom_name)
        
        return config
    
    def validate_config(self, config_name: str) -> tuple:
        """
        Validate a configuration file for completeness and correctness.
        
        Args:
            config_name: Name of configuration to validate
            
        Returns:
            Tuple of (is_valid: bool, errors: list)
        """
        try:
            config = self.load_config(config_name)
            errors = []
            
            # Check required top-level sections
            required_sections = ['global', 'spectrum_generation', 'indian_pigments']
            for section in required_sections:
                if section not in config:
                    errors.append(f"Missing required section: {section}")
            
            # Validate global parameters
            if 'global' in config:
                global_config = config['global']
                
                # Check wavenumber range
                if 'wavenumber_range' in global_config:
                    wn_range = global_config['wavenumber_range']
                    if len(wn_range) != 2 or wn_range[0] >= wn_range[1]:
                        errors.append("Invalid wavenumber_range: must be [min, max] with min < max")
                
                # Check resolution
                if 'resolution' in global_config:
                    if global_config['resolution'] <= 0:
                        errors.append("Resolution must be positive")
            
            # Validate pigment configurations
            if 'indian_pigments' in config and 'pigments' in config['indian_pigments']:
                pigments = config['indian_pigments']['pigments']
                
                for pigment_name, pigment_config in pigments.items():
                    if 'enabled' not in pigment_config:
                        errors.append(f"Pigment {pigment_name} missing 'enabled' field")
                    
                    if 'priority' not in pigment_config:
                        errors.append(f"Pigment {pigment_name} missing 'priority' field")
            
            return len(errors) == 0, errors
            
        except Exception as e:
            return False, [f"Error loading config: {str(e)}"]
    
    def get_config_summary(self, config_name: str) -> str:
        """
        Get a human-readable summary of a configuration.
        
        Args:
            config_name: Name of configuration
            
        Returns:
            Summary string
        """
        config = self.load_config(config_name)
        
        summary = f"Configuration Summary: {config_name}\n"
        summary += "=" * 50 + "\n"
        
        # Global parameters
        if 'global' in config:
            global_config = config['global']
            summary += f"Wavenumber range: {global_config.get('wavenumber_range', 'Not set')}\n"
            summary += f"Resolution: {global_config.get('resolution', 'Not set')} cm⁻¹\n"
            summary += f"Output directory: {global_config.get('output_directory', 'Not set')}\n\n"
        
        # Enabled pigments
        enabled_pigments = self.get_enabled_pigments()
        summary += f"Enabled pigments ({len(enabled_pigments)}):\n"
        for pigment in enabled_pigments:
            pigment_config = self.get_pigment_config(pigment)
            priority = pigment_config.get('priority', 'unknown')
            summary += f"  - {pigment} (priority: {priority})\n"
        
        # Dataset parameters
        if 'indian_pigments' in config and 'dataset_generation' in config['indian_pigments']:
            dataset_config = config['indian_pigments']['dataset_generation']
            summary += f"\nDataset generation:\n"
            summary += f"  Samples per pigment: {dataset_config.get('n_samples_per_pigment', 'Not set')}\n"
            summary += f"  Purity range: {dataset_config.get('purity_range', 'Not set')}\n"
            summary += f"  Weathering range: {dataset_config.get('weathering_range', 'Not set')}\n"
        
        # Mixed pigments
        if 'mixed_pigments' in config and 'generation' in config['mixed_pigments']:
            mixed_config = config['mixed_pigments']['generation']
            summary += f"\nMixed pigments:\n"
            summary += f"  Total samples: {mixed_config.get('n_samples', 'Not set')}\n"
            summary += f"  Max components: {mixed_config.get('max_components', 'Not set')}\n"
        
        return summary


def load_default_config() -> Dict[str, Any]:
    """Load the default spectrum generation configuration."""
    loader = ConfigLoader()
    return loader.get_spectrum_config()


def get_pigment_names() -> list:
    """Get list of available pigment names from configuration."""
    loader = ConfigLoader()
    return loader.get_enabled_pigments()


if __name__ == "__main__":
    # Example usage
    loader = ConfigLoader()
    
    # Load and validate config
    is_valid, errors = loader.validate_config('spectrum_generation')
    if is_valid:
        print("Configuration is valid!")
        print(loader.get_config_summary('spectrum_generation'))
    else:
        print("Configuration errors found:")
        for error in errors:
            print(f"  - {error}")
    
    # Show enabled pigments
    enabled_pigments = loader.get_enabled_pigments()
    print(f"\nEnabled pigments: {enabled_pigments}")