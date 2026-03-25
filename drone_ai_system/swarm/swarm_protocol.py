"""
Swarm coordination protocol
"""
from typing import List, Dict, Optional
import numpy as np


class SwarmCoordinator:
    def __init__(self, formation_type: str = "line"):
        """
        Initialize swarm coordinator
        
        Args:
            formation_type: Formation type ("line", "circle", "grid")
        """
        self.formation_type = formation_type
        self.leader_id = None
    
    def calculate_formation_positions(self, leader_position: Dict, 
                                     num_drones: int, spacing: float = 5.0) -> List[Dict]:
        """
        Calculate formation positions for swarm
        
        Args:
            leader_position: Leader drone position {'x': float, 'y': float, 'z': float}
            num_drones: Number of drones in formation
            spacing: Spacing between drones in meters
        
        Returns:
            List of target positions for each drone
        """
        positions = []
        
        if self.formation_type == "line":
            for i in range(num_drones):
                positions.append({
                    'x': leader_position['x'],
                    'y': leader_position['y'] + i * spacing,
                    'z': leader_position['z']
                })
        
        elif self.formation_type == "circle":
            for i in range(num_drones):
                angle = 2 * np.pi * i / num_drones
                positions.append({
                    'x': leader_position['x'] + spacing * np.cos(angle),
                    'y': leader_position['y'] + spacing * np.sin(angle),
                    'z': leader_position['z']
                })
        
        elif self.formation_type == "grid":
            grid_size = int(np.ceil(np.sqrt(num_drones)))
            for i in range(num_drones):
                row = i // grid_size
                col = i % grid_size
                positions.append({
                    'x': leader_position['x'] + row * spacing,
                    'y': leader_position['y'] + col * spacing,
                    'z': leader_position['z']
                })
        
        return positions
    
    def check_collision(self, position1: Dict, position2: Dict, 
                       min_distance: float = 2.0) -> bool:
        """
        Check if two positions are too close
        
        Args:
            position1, position2: Drone positions
            min_distance: Minimum safe distance in meters
        
        Returns:
            True if collision risk detected
        """
        distance = np.sqrt(
            (position1['x'] - position2['x'])**2 +
            (position1['y'] - position2['y'])**2 +
            (position1['z'] - position2['z'])**2
        )
        return distance < min_distance
