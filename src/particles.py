"""
Particle System Module
Untuk efek visual keren (sparkles/ledakan)
"""

import cv2
import numpy as np
import random
import math

class Particle:
    def __init__(self, x, y, color, shape='circle', vx=None, vy=None, size=None, decay=None, gravity=0):
        self.x = x
        self.y = y
        self.color = color
        self.shape = shape # 'circle', 'heart', 'star'
        
        self.size = size if size else random.randint(2, 5)
        # Random velocity if not provided
        self.vx = vx if vx is not None else random.uniform(-3, 3)
        self.vy = vy if vy is not None else random.uniform(-3, 3)
        
        self.gravity = gravity
        self.alpha = 1.0
        self.decay = decay if decay else random.uniform(0.02, 0.05)
        
    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += self.gravity # Apply gravity
        self.alpha -= self.decay
        self.size -= 0.1
        
    def is_dead(self):
        return self.alpha <= 0 or self.size <= 0

class ParticleSystem:
    def __init__(self):
        self.particles = []
        
    def emit(self, x, y, color=(0, 255, 255), count=10):
        """Spawn standard particles"""
        for _ in range(count):
            self.particles.append(Particle(x, y, color))
            
    def emit_fire(self, x, y, count=5):
        """Spawn rising fire particles"""
        for _ in range(count):
            # Fire colors: Red, Orange, Yellow
            cols = [(0, 0, 255), (0, 165, 255), (0, 255, 255)] # BGR
            col = random.choice(cols)
            vx = random.uniform(-1, 1)
            vy = random.uniform(-2, -5) # Move UP fast
            size = random.uniform(3, 8)
            self.particles.append(Particle(x, y, col, vx=vx, vy=vy, size=size, decay=0.08, gravity=-0.1))
            
    def emit_heart(self, x, y, count=2):
        """Spawn floating hearts"""
        for _ in range(count):
             # Pink/Red
             col = (147, 20, 255) # Deep Pink BGR
             vx = random.uniform(-0.5, 0.5)
             vy = random.uniform(-1, -3) # Float up faster
             size = random.uniform(30, 60) # Much larger hearts (was 5-10)
             # Slower decay for longer lasting big hearts
             self.particles.append(Particle(x, y, col, shape='heart', vx=vx, vy=vy, size=size, decay=0.01, gravity=0))

    def emit_energy(self, x, y, count=5):
        """Spawn energy ripples"""
        for _ in range(count):
             col = (255, 255, 0) # Cyan
             angle = random.uniform(0, 6.28)
             speed = random.uniform(1, 3)
             vx = math.cos(angle) * speed
             vy = math.sin(angle) * speed
             self.particles.append(Particle(x, y, col, vx=vx, vy=vy, size=3, decay=0.03, gravity=0))

    def _draw_heart(self, img, x, y, size, color):
        """Helper to draw a heart shape"""
        # Simple approximation or just a circle for MVP if too complex
        # But let's try 3 circles/triangles? Or just text? Text is slow.
        # Let's verify size before drawing
        if size < 1: return
        
        # Scaling
        s = size / 4
        
        # Two circles
        cv2.circle(img, (int(x - s), int(y - s)), int(s), color, -1)
        cv2.circle(img, (int(x + s), int(y - s)), int(s), color, -1)
        # Triangle (inverted) bottom
        pts = np.array([
            [int(x - s*2), int(y - s/2)],
            [int(x + s*2), int(y - s/2)],
            [int(x), int(y + s*2.5)]
        ], np.int32)
        cv2.fillPoly(img, [pts], color)

    def update_and_draw(self, frame):
        """Update particles and draw them on frame"""
        # Optimized: Draw directly on frame (No alpha blend) for performance
        
        alive_particles = []
        for p in self.particles:
            p.update()
            if not p.is_dead():
                if p.shape == 'heart':
                    self._draw_heart(frame, p.x, p.y, p.size, p.color)
                else:
                    cv2.circle(frame, (int(p.x), int(p.y)), int(p.size), p.color, -1)
                alive_particles.append(p)
                
        self.particles = alive_particles
        return frame
