"""
Speech Engine Module
Text-to-Speech menggunakan pyttsx3 dengan fitur repeat delay
"""

import pyttsx3
import threading
import queue
import time


class SpeechEngine:
    """
    Class untuk Text-to-Speech engine
    """
    
    def __init__(self, rate=150, volume=1.0, voice_id=None):
        """
        Inisialisasi Speech Engine
        
        Args:
            rate: Kecepatan bicara (kata per menit)
            volume: Volume suara (0.0 - 1.0)
            voice_id: ID voice yang digunakan (None untuk default)
        """
        self.engine = pyttsx3.init()
        self.rate = rate
        self.volume = volume
        
        # Set properties
        self.engine.setProperty('rate', rate)
        self.engine.setProperty('volume', volume)
        
        # Set voice jika tersedia
        if voice_id:
            self.set_voice(voice_id)
        
        # Queue untuk async speech
        self.speech_queue = queue.Queue()
        self.is_speaking = False
        self.last_spoken = ""
        self.last_spoken_time = 0
        self.repeat_delay = 3.0 # Detik sebelum boleh mengulang kata yang sama
        
        # Start speech worker thread
        self.running = True
        self.speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self.speech_thread.start()
    
    def _speech_worker(self):
        """
        Worker thread untuk memproses speech queue
        """
        # Penting untuk Windows/Thread: Initialize COM
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except ImportError:
            pass
            
        while self.running:
            try:
                text = self.speech_queue.get(timeout=0.5)
                if text:
                    print(f"[SPEECH] Saying: {text}")
                    self.is_speaking = True
                    try:
                        self.engine.say(text)
                        self.engine.runAndWait()
                    except Exception as e:
                        print(f"[ERROR] Engine say failed: {e}")
                        # Re-init engine if failed
                        try:
                            self.engine = pyttsx3.init()
                            self.engine.setProperty('rate', self.rate)
                            self.engine.setProperty('volume', self.volume)
                        except:
                            pass
                            
                    self.is_speaking = False
                    self.speech_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[ERROR] Speech worker error: {e}")
                self.is_speaking = False
    
    def speak(self, text, async_mode=True):
        """
        Mengucapkan teks
        """
        self.speak_once(text) # Use speak_once logic by default
    
    def speak_once(self, text):
        """
        Mengucapkan teks sekali (dengan delay reset)
        
        Args:
            text: Teks yang akan diucapkan
            
        Returns:
            bool: True jika berhasil masuk queue
        """
        current_time = time.time()
        
        # Cek apakah boleh bicara sekarang
        # Boleh jika:
        # 1. Text berbeda dengan sebelumnya
        # 2. ATAU Text sama TAPI waktu delay sudah lewat
        if text:
            if text != self.last_spoken or (current_time - self.last_spoken_time > self.repeat_delay):
                if not self.is_speaking:
                    self.last_spoken = text
                    self.last_spoken_time = current_time
                    self.speech_queue.put(text)
                    return True
        return False
    
    def reset_last_spoken(self):
        """
        Reset last spoken agar bisa langsung bicara lagi
        """
        self.last_spoken = ""
        self.last_spoken_time = 0
    
    def set_rate(self, rate):
        self.rate = rate
        self.engine.setProperty('rate', rate)
    
    def set_volume(self, volume):
        self.volume = max(0.0, min(1.0, volume))
        self.engine.setProperty('volume', self.volume)
    
    def get_voices(self):
        return self.engine.getProperty('voices')
    
    def set_voice(self, voice_id):
        voices = self.get_voices()
        if isinstance(voice_id, int):
            if 0 <= voice_id < len(voices):
                self.engine.setProperty('voice', voices[voice_id].id)
        else:
            for voice in voices:
                if voice.id == voice_id or voice_id in voice.name:
                    self.engine.setProperty('voice', voice.id)
                    break
    
    def list_voices(self):
        voices = self.get_voices()
        print("\n=== Available Voices ===")
        for i, voice in enumerate(voices):
            print(f"[{i}] {voice.name}")
        print("========================\n")
    
    def stop(self):
        self.running = False
        try:
            self.engine.stop()
        except:
            pass
