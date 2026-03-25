"""
Swarm drone node for multi-drone coordination
"""
import socket
import json
import threading
import time
from typing import Dict, List, Optional


class DroneNode:
    def __init__(self, drone_id: int, port: int = 5000, broadcast_ip: str = "255.255.255.255"):
        """
        Initialize drone node for swarm communication
        
        Args:
            drone_id: Unique ID for this drone
            port: UDP port for communication
            broadcast_ip: Broadcast IP address
        """
        self.drone_id = drone_id
        self.port = port
        self.broadcast_ip = broadcast_ip
        
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(('', port))
        
        self.state = {
            'drone_id': drone_id,
            'position': {'x': 0, 'y': 0, 'z': 0},
            'velocity': {'vx': 0, 'vy': 0, 'vz': 0},
            'target': None,
            'timestamp': time.time()
        }
        
        self.swarm_states = {}  # Other drones' states
        self.running = False
        self.receive_thread = None
    
    def start(self):
        """Start swarm communication"""
        self.running = True
        self.receive_thread = threading.Thread(target=self._receive_loop, daemon=True)
        self.receive_thread.start()
        print(f"Drone {self.drone_id} swarm node started")
    
    def stop(self):
        """Stop swarm communication"""
        self.running = False
        if self.receive_thread:
            self.receive_thread.join(timeout=1)
        self.sock.close()
    
    def _receive_loop(self):
        """Continuously receive messages from other drones"""
        self.sock.settimeout(0.1)
        while self.running:
            try:
                data, addr = self.sock.recvfrom(4096)
                message = json.loads(data.decode())
                
                # Ignore own messages
                if message.get('drone_id') != self.drone_id:
                    self.swarm_states[message['drone_id']] = message
            except socket.timeout:
                continue
            except Exception as e:
                print(f"Error receiving message: {e}")
    
    def broadcast_state(self):
        """Broadcast current state to swarm"""
        self.state['timestamp'] = time.time()
        message = json.dumps(self.state).encode()
        
        try:
            self.sock.sendto(message, (self.broadcast_ip, self.port))
        except Exception as e:
            print(f"Error broadcasting state: {e}")
    
    def update_state(self, position: Dict = None, velocity: Dict = None, target: Dict = None):
        """
        Update drone state
        
        Args:
            position: {'x': float, 'y': float, 'z': float}
            velocity: {'vx': float, 'vy': float, 'vz': float}
            target: {'track_id': int, 'bbox': tuple}
        """
        if position:
            self.state['position'] = position
        if velocity:
            self.state['velocity'] = velocity
        if target:
            self.state['target'] = target
    
    def get_swarm_states(self) -> Dict:
        """Get states of all drones in swarm"""
        # Remove stale states (older than 2 seconds)
        current_time = time.time()
        self.swarm_states = {
            drone_id: state for drone_id, state in self.swarm_states.items()
            if current_time - state.get('timestamp', 0) < 2.0
        }
        return self.swarm_states
    
    def assign_targets(self, detected_targets: List[Dict]) -> Optional[Dict]:
        """
        Assign targets to drones in swarm
        
        Args:
            detected_targets: List of detected targets
        
        Returns:
            Assigned target for this drone or None
        """
        swarm_states = self.get_swarm_states()
        
        # Simple assignment: each drone takes the target closest to its current target
        # or the first unassigned target
        assigned_targets = set()
        for state in swarm_states.values():
            if state.get('target'):
                assigned_targets.add(state['target'].get('track_id'))
        
        # Find unassigned target
        for target in detected_targets:
            if target['track_id'] not in assigned_targets:
                return target
        
        return None
