from __future__ import annotations

import os
import pygame


class AudioManager:
    def __init__(
        self,
        engine_sound_path: str = "assets/sounds/engine.wav",
        pedestrian_cry_path: str = "assets/sounds/pedestrian_cry.wav",
        engine_volume: float = 0.35,
        cry_volume: float = 0.9,
        moving_speed_threshold_kmh: float = 1.0,
    ) -> None:
        self.engine_sound_path = engine_sound_path
        self.pedestrian_cry_path = pedestrian_cry_path
        self.engine_volume = engine_volume
        self.cry_volume = cry_volume
        self.moving_speed_threshold_kmh = moving_speed_threshold_kmh

        self.available = False
        self.engine_playing = False

        self.engine_sound = None
        self.cry_sound = None
        self.engine_channel = None
        self.cry_channel = None

        self._init_audio()

    def _init_audio(self) -> None:
        try:
            pygame.mixer.init()

            if os.path.exists(self.engine_sound_path):
                self.engine_sound = pygame.mixer.Sound(self.engine_sound_path)
                self.engine_sound.set_volume(self.engine_volume)
            else:
                print(f"[AudioManager] Engine sound not found: {self.engine_sound_path}")

            if os.path.exists(self.pedestrian_cry_path):
                self.cry_sound = pygame.mixer.Sound(self.pedestrian_cry_path)
                self.cry_sound.set_volume(self.cry_volume)
            else:
                print(f"[AudioManager] Pedestrian cry sound not found: {self.pedestrian_cry_path}")

            self.engine_channel = pygame.mixer.Channel(0)
            self.cry_channel = pygame.mixer.Channel(1)

            self.available = True

        except Exception as exc:
            self.available = False
            print(f"[AudioManager] Audio disabled: {exc}")

    def update_engine(self, speed_kmh: float) -> None:
        if not self.available or self.engine_sound is None or self.engine_channel is None:
            return

        if speed_kmh > self.moving_speed_threshold_kmh:
            if not self.engine_playing:
                self.engine_channel.play(self.engine_sound, loops=-1)
                self.engine_playing = True
        else:
            if self.engine_playing:
                self.engine_channel.stop()
                self.engine_playing = False

    def play_pedestrian_cry(self) -> None:
        if not self.available or self.cry_sound is None or self.cry_channel is None:
            return

        self.cry_channel.play(self.cry_sound)

    def stop_engine(self) -> None:
        if self.engine_channel is not None:
            self.engine_channel.stop()
        self.engine_playing = False

    def close(self) -> None:
        try:
            self.stop_engine()
            pygame.mixer.quit()
        except Exception:
            pass