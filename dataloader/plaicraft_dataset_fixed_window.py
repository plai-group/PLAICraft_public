#!/usr/bin/env python3

import os
import sqlite3
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import math
import traceback
import pickle
import logging
import numpy as np
from collections import defaultdict
import h5py 

class PlaicraftMapDataset(Dataset):
    LATENT_FPS = 10  # Video latent frames per second
    VIDEO_LATENTS_PER_BATCH = 100  # Number of video latents per stored batch file
    AUDIO_TOKEN_FRAME_RATE = 75  # Audio tokens per second
    USE_FP16 = True
    BINS_PER_FRAME = 10  # Number of bins per frame for mouse movement
    CLIP_MOUSE_DX = (-150.0, 150.0)
    CLIP_MOUSE_DY = (-100.0, 100.0)
    KEY_PRESS_ENC_PER_FRAME = 5

    def __init__(self, dataset_path, modalities, window_length_frames=1, hop_length_frames=None, player_names=None, global_database_path=None):
        """
        Initialize the PlaicraftMapDataset.

        Args:
            dataset_path (str): Path to the dataset.
            modalities (list): List of modalities to load (e.g., ["video", "audio_in", "audio_out", "action"]).
            window_length_frames (int): Number of frames in each window.
            hop_length_frames (int, optional): Number of frames to move the window at each step. Defaults to window_length_frames (no overlap).
            player_names (list of str, optional): List of player names whose data to load.
            global_database_path (str): Path to the global metadata database
        """
        assert isinstance(window_length_frames, int) and window_length_frames > 0, \
            f"window_length_frames must be a positive integer, but got {window_length_frames}."

        if hop_length_frames is None:
            hop_length_frames = window_length_frames
        else:
            assert isinstance(hop_length_frames, int) and hop_length_frames > 0, \
                f"hop_length_frames must be a positive integer, but got {hop_length_frames}."

        if player_names is not None:
            assert isinstance(player_names, list) and all(isinstance(name, str) for name in player_names), \
                f"player_names must be a list of strings, but got {player_names}."

        self.dataset_path = Path(dataset_path)
        self.modalities = sorted(modalities)
        self.window_length_frames = window_length_frames
        self.hop_length_frames = hop_length_frames
        self.player_names = player_names

        if global_database_path is None:
            self.global_db_path = self.dataset_path / "global_database.db"
        else:
            self.global_db_path = global_database_path
        self.connection = None
        self.session_windows = []

        self._init_dataset()

    def _init_dataset(self):
        print("trying to open global database: ", self.global_db_path)
        self.connection = sqlite3.connect(f'file:{self.global_db_path}?mode=ro', uri=True)
        self._load_sessions()
        self._build_index()

    def _load_sessions(self):
        cur = self.connection.cursor()

        effective_modalities = [m for m in self.modalities if m not in ("action", "mouse", "keyboard")]
        base_conditions = [f"{mod} = 1" for mod in effective_modalities]
        if "action" in self.modalities:
            base_conditions.append("mouse = 1 AND keyboard = 1")
        modalities_conditions = " AND ".join(base_conditions) if base_conditions else "1=1"

        params = []
        if self.player_names:
            placeholders = ','.join('?' * len(self.player_names))
            player_condition = f" AND player_name IN ({placeholders})"
            params.extend(self.player_names)
        else:
            player_condition = ""

        query = f"""
            SELECT session_id, player_name, start_time, frame_count, fps
            FROM session_metadata
            WHERE {modalities_conditions}{player_condition}
            ORDER BY player_name, start_time
        """
        try:
            cur.execute(query, params)
            session_rows = cur.fetchall()
            self.sessions = []
            for row in session_rows:
                session_id, player_name, start_time, frame_count, fps = row
                latent_frame_count = int(frame_count * (self.LATENT_FPS / fps))
                self.sessions.append({
                    "session_id": session_id,
                    "player_name": player_name,
                    "start_time": start_time,
                    "latent_frame_count": latent_frame_count
                })
            logging.info(f"Loaded {len(self.sessions)} sessions for player(s): {self.player_names}")
        except sqlite3.Error as e:
            logging.error(f"Error querying session_metadata: {e}")
            self.sessions = []

    def _build_index(self):
        self.session_windows = []
        player_sessions = defaultdict(list)
        for session in self.sessions:
            player_sessions[session["player_name"]].append(session)

        for player, sessions in player_sessions.items():
            sorted_sessions = sorted(sessions, key=lambda x: x["start_time"])

            session_frame_ranges = []
            cumulative_frames = 0
            for sess in sorted_sessions:
                start_frame = cumulative_frames
                end_frame = start_frame + sess["latent_frame_count"]
                session_frame_ranges.append({
                    "session_id": sess["session_id"],
                    "start_frame_in_player": start_frame,
                    "end_frame_in_player": end_frame,
                    "latent_frame_count": sess["latent_frame_count"]
                })
                cumulative_frames = end_frame

            total_frames = cumulative_frames
            window_start = 0
            while window_start + self.window_length_frames <= total_frames:
                window_end = window_start + self.window_length_frames
                covered_sessions = []
                for sess in session_frame_ranges:
                    sess_start = sess["start_frame_in_player"]
                    sess_end = sess["end_frame_in_player"]
                    if sess_end <= window_start:
                        continue
                    if sess_start >= window_end:
                        break
                    overlap_start = max(sess_start, window_start)
                    overlap_end = min(sess_end, window_end)
                    frame_start_in_session = overlap_start - sess_start
                    frame_end_in_session = overlap_end - sess_start
                    covered_sessions.append({
                        "session_id": sess["session_id"],
                        "start_frame": frame_start_in_session,
                        "end_frame": frame_end_in_session
                    })
                unique_covered_sessions = []
                seen_session_ids = set()
                for sess in covered_sessions:
                    if sess["session_id"] not in seen_session_ids:
                        unique_covered_sessions.append(sess)
                        seen_session_ids.add(sess["session_id"])

                self.session_windows.append({
                    "player_name": player,
                    "window_start_frame": window_start,
                    "window_end_frame": window_end,
                    "covered_sessions": unique_covered_sessions
                })
                window_start += self.hop_length_frames

        self.total_windows = len(self.session_windows)
        logging.info(f"Total windows: {self.total_windows}")

        if not self.total_windows:
            player_info = f" for players {self.player_names}" if self.player_names else ""
            raise ValueError(f"No valid data found{player_info} or the specified modalities.")

    def __len__(self):
        return self.total_windows

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.total_windows:
            raise IndexError(f"Index {idx} out of range.")

        window_info = self.session_windows[idx]
        player_name = window_info["player_name"]
        window_start_frame = window_info["window_start_frame"]
        window_end_frame = window_info["window_end_frame"]
        covered_sessions = window_info["covered_sessions"]

        # ---------- payload containers ----------
        data = {
            "metadata": [],
            "video": [],
            "audio_in": [],
            "audio_out": [],
            "action": {
                "mouse_movement": [],
                "key_press":[],
            },
            "transcript_in":  [],
            "transcript_out": [],
        }

        concat_buf = {m: [] for m in self.modalities if m != "action"}

        for sess in covered_sessions:
            session_id  = sess["session_id"]
            start_frame = sess["start_frame"]
            end_frame   = sess["end_frame"]

            session_info = self._load_session_info(session_id)

            sess_start_ts = int((start_frame / self.LATENT_FPS) * 1000)
            sess_end_ts   = int((end_frame   / self.LATENT_FPS) * 1000)

            data["metadata"].append({
                "player_id": session_info["player_id"],
                "player_name": session_info["player_name"],
                "player_email": session_info.get("player_email"),
                "player_gender": session_info.get("player_gender"),
                "player_skill_level": session_info.get("player_skill_level"),
                "session_id": session_id,
                "session_start_timestamp": session_info["start_time"],
                "start_frame": start_frame,
                "end_frame": end_frame,
                "window_length_frames": end_frame - start_frame,
            })

            if "video" in self.modalities and session_info["modality_flags"]["video"]:
                v = self._load_video_encodings(
                        session_info["paths"]["video_encodings"],
                        start_frame, end_frame, session_id)
                concat_buf["video"].append(v)

            if "audio_in" in self.modalities and session_info["modality_flags"]["audio_in"]:
                a_in = self._load_audio_encodings(
                        session_info["paths"]["audio_in_encodings"],
                        sess_start_ts, sess_end_ts)
                concat_buf["audio_in"].append(a_in)
                data["transcript_in"].extend(
                        self._load_transcripts(session_info["paths"]["db"],
                                               session_id, "transcript_in",
                                               sess_start_ts, sess_end_ts))

            if "audio_out" in self.modalities and session_info["modality_flags"]["audio_out"]:
                a_out = self._load_audio_encodings(
                        session_info["paths"]["audio_out_encodings"],
                        sess_start_ts, sess_end_ts)
                concat_buf["audio_out"].append(a_out)
                data["transcript_out"].extend(
                        self._load_transcripts(session_info["paths"]["db"],
                                               session_id, "transcript_out",
                                               sess_start_ts, sess_end_ts))

            if ("action" in self.modalities and
                session_info["modality_flags"]["mouse"] and
                session_info["modality_flags"]["keyboard"]):

                sub_len = end_frame - start_frame
                act = self._load_action_data(session_info["paths"]["db"],
                                             session_id, sess_start_ts,
                                             sess_end_ts, sub_len)

                if act and act.get("mouse_movement") is not None:
                    data["action"]["mouse_movement"].append(act["mouse_movement"])
                else:
                    zeros = torch.zeros((2, self.BINS_PER_FRAME * sub_len),
                                        dtype=torch.float32)
                    data["action"]["mouse_movement"].append(zeros)

                if act and act.get("key_press") is not None:
                    data["action"]["key_press"].append(act["key_press"])
                else:
                    zeros = torch.zeros((16, self.KEY_PRESS_ENC_PER_FRAME * sub_len),
                                        dtype=torch.float32)
                    data["action"]["key_press"].append(zeros)

        for mod in ["video", "audio_in", "audio_out"]:
            if mod in self.modalities:
                if concat_buf[mod]:
                    if mod == "video":
                        data[mod] = torch.cat(concat_buf[mod], dim=0)
                    else:
                        data[mod] = torch.cat(concat_buf[mod], dim=1)
                else:
                    if mod == "video":
                        data[mod] = torch.zeros((self.window_length_frames, 4, 96, 160),
                                                dtype=torch.float16 if self.USE_FP16 else torch.float32)
                    else:
                        tok = math.ceil((self.window_length_frames / self.LATENT_FPS) *
                                        self.AUDIO_TOKEN_FRAME_RATE)
                        data[mod] = torch.zeros((128, tok),
                                                dtype=torch.float16 if self.USE_FP16 else torch.float32)

        for subk, bins, dim in (("mouse_movement", self.BINS_PER_FRAME,   2),
                                ("key_press",      self.KEY_PRESS_ENC_PER_FRAME, 16)):
            if self.modalities.count("action"):
                if data["action"][subk]:
                    data["action"][subk] = torch.cat(data["action"][subk], dim=1)
                else:
                    data["action"][subk] = torch.zeros(
                        (dim, bins * self.window_length_frames),
                        dtype=torch.float32)
        data["valid_mask"] = torch.ones(self.window_length_frames, 1, dtype=torch.bool)
        return data
    
    def _get_connection(self):
        """Lazy initialization of the SQLite connection.
           This ensures that each worker (after forking) creates its own connection."""
        if self.connection is None:
            self.connection = sqlite3.connect(f'file:{self.global_db_path}?mode=ro', uri=True)
        return self.connection

    def _load_session_info(self, session_id):
        cur = self._get_connection().cursor()
        cur.execute("""
            SELECT session_id, video, audio_in, audio_out, mouse, keyboard, fps, frame_count, start_time, player_email, player_name, player_id, player_gender, player_skill_level
            FROM session_metadata WHERE session_id = ?
        """, (session_id,))
        session_info = cur.fetchone()
        if not session_info:
            raise ValueError(f"No session info found for session ID: {session_id}")

        (sid, vid, aud_in, aud_out, m, kb, fps, fc, st, p_email, p_name, player_id, player_gender, player_skill_level) = session_info
        session_folder = self.dataset_path / p_email / sid
        modality_flags = {
            "video": vid,
            "audio_in": aud_in,
            "audio_out": aud_out,
            "mouse": m,
            "keyboard": kb
        }
        return {
            "session_id": sid,
            "player_name": p_name,
            "player_id": player_id,
            "player_gender": player_gender,
            "player_skill_level": player_skill_level,
            "player_email": p_email,
            "fps": fps,
            "frame_count": fc,
            "start_time": st,
            "modality_flags": modality_flags,
            "paths": {
                "video_encodings": session_folder / "encoded_video",
                "audio_in_encodings": session_folder / "encoded_audio_continuous" / f"{sid}_encoded_audio_in.hdf5",
                "audio_out_encodings": session_folder / "encoded_audio_continuous" / f"{sid}_encoded_audio_out.hdf5",
                "db": session_folder / f"{sid}.db"
            }
        }

    def _load_transcripts(self, db_path, session_id, table_name, start_timestamp, end_timestamp):
        try:
            con = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
            cur = con.cursor()
            cur.execute(f"""
                SELECT word, start_time, end_time
                FROM {table_name}
                WHERE session_id=?
                  AND (start_time >= ? AND end_time <= ?)
            """, (session_id, start_timestamp, end_timestamp))
            transcripts = cur.fetchall()
            con.close()
            return transcripts
        except:
            return []

    def _load_video_encodings(self, encodings_dir, start_frame, end_frame, session_id):
        batch_idx_start = start_frame // self.VIDEO_LATENTS_PER_BATCH
        batch_idx_end = (end_frame - 1) // self.VIDEO_LATENTS_PER_BATCH

        accumulated_latents = []
        accumulated_min_vals = []
        accumulated_scales = []

        for batch_idx in range(batch_idx_start, batch_idx_end + 1):
            batch_file = encodings_dir / f"batch_{batch_idx:04d}.pt"
            if not batch_file.exists():
                raise FileNotFoundError(f"Latent file {batch_file} not found for session {session_id}")

            batch_data = torch.load(batch_file, weights_only=True)
            quantized_latents = batch_data['quantized_latents']
            min_vals = batch_data['min_vals']
            scales = batch_data['scales']

            accumulated_latents.append(quantized_latents)
            accumulated_min_vals.append(min_vals)
            accumulated_scales.append(scales)

        accumulated_latents = torch.cat(accumulated_latents, dim=0)
        accumulated_min_vals = torch.cat(accumulated_min_vals, dim=0)
        accumulated_scales = torch.cat(accumulated_scales, dim=0)

        global_start_idx = start_frame - batch_idx_start * self.VIDEO_LATENTS_PER_BATCH
        global_end_idx = global_start_idx + (end_frame - start_frame)

        sliced_latents = accumulated_latents[global_start_idx:global_end_idx]
        sliced_min_vals = accumulated_min_vals[global_start_idx:global_end_idx]
        sliced_scales = accumulated_scales[global_start_idx:global_end_idx]

        dequantized_latents = self._dequantize_from_int8(sliced_latents, sliced_min_vals, sliced_scales)

        expected_length = end_frame - start_frame
        current_length = dequantized_latents.shape[0]
        if current_length < expected_length:
            padding_size = expected_length - current_length
            pad_shape = (padding_size,) + dequantized_latents.shape[1:]
            padding = torch.zeros(pad_shape, dtype=dequantized_latents.dtype)
            dequantized_latents = torch.cat([dequantized_latents, padding], dim=0)

        return dequantized_latents

    def _dequantize_from_int8(self, quantized_tensor, min_val, scale):
        while min_val.dim() < quantized_tensor.dim():
            min_val = min_val.unsqueeze(-1)
        while scale.dim() < quantized_tensor.dim():
            scale = scale.unsqueeze(-1)
        dequantized = quantized_tensor.to(torch.float32) * scale + min_val
        return dequantized.half() if self.USE_FP16 else dequantized

    def _load_audio_encodings(self, audio_encodings_path, start_ms, end_ms):
        try:
            with h5py.File(audio_encodings_path, "r") as hf:
                tokens_dataset = hf["audio_latents"]
                duration_ms = end_ms - start_ms
                expected_audio_tokens = math.ceil((duration_ms / 1000) * self.AUDIO_TOKEN_FRAME_RATE)
                start_token = int(start_ms / 1000 * self.AUDIO_TOKEN_FRAME_RATE)
                end_token = start_token + expected_audio_tokens

                slice_np = tokens_dataset[0, :, start_token:end_token]
                tokens = torch.tensor(slice_np)
            if tokens.dim() == 3 and tokens.size(0) == 1:
                tokens = tokens.squeeze(0)
            elif tokens.dim() == 2:
                pass
            else:
                raise ValueError(f"Unexpected audio tokens shape: {tokens.shape}")

            current_tokens = tokens.shape[-1]
            if current_tokens > expected_audio_tokens:
                tokens = tokens[:, :expected_audio_tokens]
            if current_tokens < expected_audio_tokens:
                pad_size = expected_audio_tokens - current_tokens
                pad = torch.zeros((128, pad_size), dtype=tokens.dtype)
                tokens = torch.cat([tokens, pad], dim=-1)
            return tokens

        except Exception as e:
            logging.error(f"Error loading audio encodings from {audio_encodings_path}: {e}")
            return torch.zeros((128, 1), dtype=torch.float32)

    def _load_action_data(self, db_path, session_id, start_timestamp, end_timestamp, sub_session_frames):
        try:
            con = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
            action_data = {}
            mm = self._load_mouse_movement(con, session_id, start_timestamp, end_timestamp, sub_session_frames)
            action_data["mouse_movement"] = mm if torch.any(mm != 0) else None
            kp = self._load_key_press_encoding(con, session_id, start_timestamp, end_timestamp, sub_session_frames)
            action_data["key_press"] = kp
            con.close()

            if all(val is None for val in action_data.values()):
                return None
            return action_data
        except Exception as e:
            logging.error(f"Error loading action data for session_id {session_id}: {e}")
            return None

    def _load_mouse_movement(self, con, session_id, start_timestamp, end_timestamp, sub_session_frames):
        try:
            cur = con.cursor()
            cur.execute("""
                SELECT timestamp, mouseDX, mouseDY
                FROM mouse_movement
                WHERE session_id=?
                AND timestamp >= ?
                AND timestamp < ?
                ORDER BY timestamp ASC
            """, (session_id, start_timestamp, end_timestamp))
            rows = cur.fetchall()

            if not rows:
                return torch.zeros((2, self.BINS_PER_FRAME * sub_session_frames), dtype=torch.float32)

            events = np.array(rows, dtype=np.float32)

            frame_length_ms = 1000.0 / self.LATENT_FPS
            dt = events[:, 0] - start_timestamp

            frame_indices = np.floor(dt / frame_length_ms).astype(np.int32)
            frame_indices = np.clip(frame_indices, 0, sub_session_frames - 1)

            dt_in_frame = dt - frame_indices * frame_length_ms
            bin_width = frame_length_ms / self.BINS_PER_FRAME
            bin_indices = np.floor(dt_in_frame / bin_width).astype(np.int32)
            bin_indices = np.clip(bin_indices, 0, self.BINS_PER_FRAME - 1)

            overall_bin_indices = frame_indices * self.BINS_PER_FRAME + bin_indices
            total_bins = sub_session_frames * self.BINS_PER_FRAME

            binned_dx = np.bincount(overall_bin_indices, weights=events[:, 1], minlength=total_bins)
            binned_dy = np.bincount(overall_bin_indices, weights=events[:, 2], minlength=total_bins)

            binned_dx = binned_dx.reshape((sub_session_frames, self.BINS_PER_FRAME))
            binned_dy = binned_dy.reshape((sub_session_frames, self.BINS_PER_FRAME))

            binned_dx = np.where((binned_dx < self.CLIP_MOUSE_DX[0]) | (binned_dx > self.CLIP_MOUSE_DX[1]),
                                 0.0, binned_dx)
            binned_dy = np.where((binned_dy < self.CLIP_MOUSE_DY[0]) | (binned_dy > self.CLIP_MOUSE_DY[1]),
                                 0.0, binned_dy)

            binned_data = np.concatenate([binned_dx.reshape(1, -1), binned_dy.reshape(1, -1)], axis=0)

            return torch.tensor(binned_data, dtype=torch.float32)
        except Exception as e:
            logging.error(f"Error loading mouse movement: {e}")
            return torch.zeros((2, self.BINS_PER_FRAME * sub_session_frames), dtype=torch.float32)

    def _load_key_press_encoding(self, con, session_id, start_timestamp, end_timestamp, sub_session_frames):
        try:
            cur = con.cursor()
            frame_length_ms = 1000 / self.LATENT_FPS
            cur.execute("""
                SELECT start_timestamp, end_timestamp, encoding
                FROM key_press_encodings
                WHERE session_id=?
                AND end_timestamp >= ?
                AND start_timestamp < ?
                ORDER BY start_timestamp
            """, (session_id, start_timestamp, end_timestamp))
            rows = cur.fetchall()

            enc_map = {}
            for (st, et, enc_blob) in rows:
                enc_map[(st, et)] = enc_blob

            all_encs = []
            for frame_idx in range(sub_session_frames):
                f_start = int(start_timestamp + frame_idx * frame_length_ms)
                f_end = int(f_start + frame_length_ms)
                encoding_blob = enc_map.get((f_start, f_end), None)
                if encoding_blob is not None:
                    encoding_array = pickle.loads(encoding_blob)
                    enc_tensor = torch.tensor(encoding_array, dtype=torch.float32)
                else:
                    enc_tensor = torch.zeros((16, self.KEY_PRESS_ENC_PER_FRAME), dtype=torch.float32)
                all_encs.append(enc_tensor)
            if not all_encs:
                return None
            return torch.cat(all_encs, dim=1)
        except Exception as e:
            logging.error(f"Error loading key_press encoding: {e}")
            return None

    def collate_fn(self, batch):
        collated_batch = {
            "metadata": [],
            "video": [],
            "audio_in": [],
            "audio_out": [],
            "action": {
                "mouse_movement": [],
                "key_press": []
            },
            "transcript_in": [],
            "transcript_out": [],
            "valid_mask": []
        }

        for item in batch:
            collated_batch["metadata"].append(item["metadata"])
            if "video" in self.modalities:
                collated_batch["video"].append(
                    item["video"].reshape(-1, 2, *item["video"].shape[1:])
                )
            if "audio_in" in self.modalities:
                collated_batch["audio_in"].append(
                    item["audio_in"].permute(1, 0).reshape(-1, 15, item["audio_in"].shape[0])
                )
            if "audio_out" in self.modalities:
                collated_batch["audio_out"].append(
                    item["audio_out"].permute(1, 0).reshape(-1, 15, item["audio_out"].shape[0])
                )
            if "action" in self.modalities:
                mm = item["action"]["mouse_movement"].permute(1, 0)
                mm = mm.reshape(-1, 2, 10, item["action"]["mouse_movement"].shape[0])
                collated_batch["action"]["mouse_movement"].append(mm)

                kp = item["action"]["key_press"].permute(1, 0)
                kp = kp.reshape(-1, 2, 5, item["action"]["key_press"].shape[0])
                collated_batch["action"]["key_press"].append(kp)

            collated_batch["transcript_in"].append(item["transcript_in"])
            collated_batch["transcript_out"].append(item["transcript_out"])
            collated_batch["valid_mask"].append(
                item["valid_mask"].reshape(-1, 2, 1)
            )

        # Stack them
        for mod in ["video", "audio_in", "audio_out"]:
            try:
                collated_batch[mod] = torch.stack(collated_batch[mod], dim=0)
            except Exception as e:
                logging.error(f"Error stacking modality '{mod}': {e}")
                collated_batch[mod] = None

        for subk in ["mouse_movement", "key_press"]:
            if collated_batch["action"][subk]:
                try:
                    collated_batch["action"][subk] = torch.stack(collated_batch["action"][subk], dim=0)
                except Exception as e:
                    logging.error(f"Error stacking action data for subkey '{subk}': {e}")
                    collated_batch["action"][subk] = None
            else:
                collated_batch["action"][subk] = None
        collated_batch["valid_mask"] = torch.stack(collated_batch["valid_mask"], dim=0)
        return collated_batch

    @staticmethod
    def add_command_line_options(argparser):
        argparser.add_argument('--dataset_path', type=str, default=None,
            help='Path to the dataset folder containing session data.'
        )
        argparser.add_argument('--modalities', type=str, nargs='+',
            default=["video", "audio_in", "audio_out", "action"],
            help='List of modalities to load (e.g., ["video", "audio_in", "audio_out", "action"]).'
        )
        argparser.add_argument('--window_length_frames', type=int, default=10,
            help='Number of frames per window (e.g., 1000 frames = 100000ms at 10Hz).'
        )
        argparser.add_argument('--hop_length_frames', type=int, default=None,
            help='Number of frames to move the window at each step. Defaults to window_length_frames (no overlap).'
        )
        argparser.add_argument('--player_names', type=str, nargs='*', default=["Dante", "Xander", "Morgan"],
            help='List of player names whose data to load.'
        )
        argparser.add_argument(
            '--global_database_path', type=str, default=None,
            help='Path to the global database file.'
        )
        argparser.add_argument('--batch_size', type=int, default=1,
            help='Batch size for the DataLoader.'
        )
        argparser.add_argument('--num_workers', type=int, default=4,
            help='Number of worker processes for data loading.'
        )
        argparser.add_argument('--shuffle', action='store_true',
            help='Shuffle the data.'
        )

    def __del__(self):
        if hasattr(self, "connection") and self.connection:
            try:
                self.connection.close()
            except Exception:
                pass
            self.connection = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["connection"] = None
        return state


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(description="Plaicraft Map Dataset Loader (Action: mouse movement + keypress)")
    PlaicraftMapDataset.add_command_line_options(parser)
    args = parser.parse_args()

    try:
        dataset = PlaicraftMapDataset(
            dataset_path=args.dataset_path,
            modalities=args.modalities,
            window_length_frames=args.window_length_frames,
            hop_length_frames=args.hop_length_frames,
            player_names=args.player_names,
            global_database_path=args.global_database_path
        )

        data_loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=args.shuffle,
            collate_fn=dataset.collate_fn,
            persistent_workers=True
        )

        num_batches_to_test = 10
        for batch_idx, batch_data in enumerate(data_loader):
            print(f"\n=== Batch {batch_idx} ===")
            print("Metadata in this batch:")
            print(batch_data["metadata"])

            if "video" in dataset.modalities and batch_data["video"] is not None:
                print("Video tensor shape:", batch_data["video"].shape)
            if "audio_in" in dataset.modalities and batch_data["audio_in"] is not None:
                print("Audio_in shape:", batch_data["audio_in"].shape)
            if "audio_out" in dataset.modalities and batch_data["audio_out"] is not None:
                print("Audio_out shape:", batch_data["audio_out"].shape)

            if "action" in dataset.modalities:
                mm = batch_data["action"]["mouse_movement"]
                kp = batch_data["action"]["key_press"]
                if mm is not None:
                    print("Mouse movement shape:", mm.shape)
                if kp is not None:
                    print("Key press shape:", kp.shape)

            print("Transcript_in lengths:", [len(x) for x in batch_data["transcript_in"]])
            print("Transcript_out lengths:", [len(x) for x in batch_data["transcript_out"]])

            if batch_idx + 1 == num_batches_to_test:
                break

    except Exception as e:
        logger.error(f"An error occurred: {e}")
        traceback.print_exc()
