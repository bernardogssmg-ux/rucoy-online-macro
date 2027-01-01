from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from vision import Enemy, FrameAnalysis, SAFE_WALK_BOUNDS, is_safe_game_point, terrain_motion, weapon_patch_diff

SC_Q = 0x03  # tecla 2 = skill
SC_W = 0x04  # tecla 3 = poção MP
SC_E = 0x05  # tecla 4 = poção HP

_WALK_DIRS = (
    (1.0, 0.0),
    (0.75, -0.75),
    (0.0, -1.0),
    (-0.75, -0.75),
    (-1.0, 0.0),
    (-0.75, 0.75),
    (0.0, 1.0),
    (0.75, 0.75),
)


@dataclass
class MacroConfig:
    mode: str = "melee"             # "melee" (1.65 tiles) or "ranged" (4.60 tiles)
    click_cooldown: float = 0.12
    same_mob_retry_sec: float = 0.95  # evita 2o clique no mesmo mob (que cancela a caixa vermelha no Rucoy)
    auto_hp: bool = True
    hp_threshold: float = 0.45
    auto_mp: bool = False
    mp_threshold: float = 0.30
    potion_cooldown: float = 1.6
    anti_exhaust_sec: float = 420.0
    migrate_on_exhaust: bool = False  # quando True (ou ao ver msg vermelha), anda 8 passos (~25+ tiles) p/ outra sala
    migrate_steps: int = 8
    unreachable_escape_steps: int = 4  # passos verificados p/ sair rapido ao detectar mob fora de alcance
    stuck_timeout_sec: float = 90.0  # treino lento tira ~1-2% HP a cada 15-30s; 90s evita troca precoce
    idle_patrol: bool = True          # ON by default now
    idle_patrol_sec: float = 0.85     # Comeca a clicar no chao rapido apos sair do combate
    walk_step_tiles: float = 4.8      # Clique longo no limite da tela p/ passada continua
    walk_verify_sec: float = 0.72     # Tempo minimo p/ detectar inicio do movimento ou parede
    walk_settle_sec: float = 0.35     # Tempo sem movimento de camera confirmando fim da caminhada
    walk_max_sec: float = 3.2         # Teto de seguranca p/ concluir uma unica caminhada
    min_motion_score: float = 1.1     # Diferenca minima do chao confirmando movimento
    target_priority: str = "min_hp"     # "min_hp" | "max_hp" (manter 3-4 mobs vivos p/ Defesa)
    nav_mode: str = "explore"           # "explore" | "circuit" | "spot"
    circuit_steps: int = 8              # passos antes de inverter sentido no modo "circuit"
    unstick_10hit: str = "off"          # "off" | "skill_q" | "switch_mob"
    no_damage_sec: float = 12.0         # destrava regra dos 10 hits se HP do mob nao cair em 12s
    ptrain_mode: bool = False           # Power Train: lura >=3 mobs colados e usa Skill Q ate matar todos
    ptrain_interval_sec: float = 1.5
    ptrain_min_mobs: int = 3
    ptrain_mp_low: float = 0.15
    ptrain_mp_fail_limit: int = 3
    auto_loot: bool = False             # coleta drop proximo logo apos kill
    panic_hp: float = 0.22              # alerta sonoro se HP <= 22% e pocao nao subir HP
    alert_on_pk: bool = True            # alerta se detectar caveira PK
    strong_sword: bool = False          # mob sem dano por strong_sword_sec -> equipa espada amarela, mata, volta p/ treino
    strong_sword_sec: float = 420.0
    farm_mode: bool = False             # modo farm: nunca troca para a espada de treino (mata rapido)


# Botao da arma melee (HUD direito) e a celula logo a esquerda no popup de armas, em tiles a partir
# do canto inferior direito. Medido em print 1024x576 (tile=64): slot (956-1022, 369-435).
_SWORD_SLOT_DX, _SWORD_SLOT_DY, _SWORD_CELL_W = 0.54, 2.72, 1.03

@dataclass(frozen=True)
class Action:
    kind: str       # "none" | "click" | "hud_click" (clique no HUD, sem filtro de zona segura) | "key"
    x: int = 0
    y: int = 0
    scancode: int = 0
    reason: str = ""
    alert: bool = False


class TrainerEngine:
    def __init__(self, config: MacroConfig | None = None) -> None:
        self.config = config or MacroConfig()
        self.reset()

    def reset(self) -> None:
        self._had_target: bool = False
        self._target_start: float = 0.0
        self._current_age: float = 0.0
        self._last_progress: float = 0.0
        self._last_hp: float | None = None
        self._last_click: float = -1e9
        self._last_potion: float = -1e9
        self._last_skill: float = -1e9
        self._last_combat: float | None = None
        self._kills: int = 0
        self._blacklist: dict[tuple[int, int], tuple[float, float, float]] = {}
        self._walk_status: str = ""
        self._pending_walk_sig: tuple[int, ...] | None = None
        self._pending_walk_slot: tuple[int, int] | None = None
        self._walk_click_time: float = -1e9
        self._walk_dir_idx: int = 0
        self._heading_dir: int = 0
        self._turn_sign: int = 1
        self._consecutive_failed_walks: int = 0
        self._blocked_dirs: dict[int, tuple[float, float, float, float]] = {}
        self._approach_sig: tuple[int, ...] | None = None
        self._last_approach_move: float = 0.0
        self._target_lost_frames: int = 0
        self._last_target_seen: float = -1e9
        self._last_target_slot: tuple[int, int] | None = None
        self._last_target_xy: tuple[float, float] | None = None
        self._migrate_steps_left: int = 0
        self._last_exhaust_migrate: float = -1e9
        self._potions_used: int = 0
        self._exhaust_migrations: int = 0
        self._hud_lost_frames: int = 0
        self._hud_lost_since: float | None = None
        self._panic_pots: int = 0
        self._last_unstick: float = -1e9
        self._circuit_counter: int = 0
        self._pk_fleeing: bool = False
        self._pk_last_seen: float = -1e9
        self._pk_flee_start: float = -1e9
        self._pk_flee_start_odom: tuple[float, float] = (0.0, 0.0)
        self._pk_breakout: bool = False
        self._sword_strong: bool = False   # espada forte equipada (controlada pela maquina de estados por posicao)
        self._macro_equipped_strong: bool = False
        self._swap_step: int = 0           # 0=idle, 1=abrindo menu, 2=equipando arma, 3=fechando menu apos falha
        self._swap_target_strong: bool = False
        self._swap_next: float = 0.0
        self._swap_action_ts: float = 0.0
        self._swap_retries: int = 0
        self._swap_missing_until: float = 0.0
        self._swap_pre_cell_sig: tuple[int, ...] = ()
        self._swap_pre_slot_sig: tuple[int, ...] = ()
        self._swap_pre_training: bool | None = None
        self._swap_slot_opened: bool = False
        self._swap_pre_equip_slot_sig: tuple[int, ...] = ()
        self._swap_open_cell_sig: tuple[int, ...] = ()
        self._swap_pre_terrain_sig: tuple[int, ...] = ()
        self._swap_target_xy: tuple[int, int] | None = None
        self._spawn_grace: dict[tuple[int, int], float] = {}
        self._strong_kill_active: bool = False
        self._strong_kill_progress: float = 0.0
        self._breakout: bool = False       # preso entre parede e mobs: matando os colados p/ sair
        self._breakout_steps: int = 0      # passos de migracao a retomar depois
        self._breakout_start: float = 0.0
        self._last_loot_click: float = -1e9
        self._loot_clicks_streak: int = 0
        self._loot_pause_until: float = 0.0
        self._odom_x: float = 0.0
        self._odom_y: float = 0.0
        self._visited_pts: list[tuple[float, float]] = [(0.0, 0.0)]
        self._walk_peak_motion: float = 0.0
        self._last_walk_frame_sig: tuple[int, ...] | None = None
        self._walk_settle_sig: tuple[int, ...] | None = None
        self._walk_moving: bool = False
        self._walk_last_move_time: float = -1e9
        self._walk_is_travel: bool = False
        self._last_walk_step_tiles: float = 3.5
        self._ignore_far_target_until: float = 0.0  # mob inalcancavel segue com caixa vermelha no jogo
        self._pending_attack_slot: tuple[int, int] | None = None
        self._pending_attack_clicks: int = 0
        self._pending_attack_hp: float | None = None
        self._slot_click_counts: dict[tuple[int, int], tuple[int, float]] = {}
        self._last_mob_click_slot: tuple[int, int] | None = None
        self._last_mob_click_time: float = -1e9
        self._last_mob_click_dist: float = 0.0
        self._last_action_was_mob_click: bool = False
        self._last_reconnect: float = -1e9
        self._last_back_click: float = -1e9
        self._unreachable_fleeing: bool = False
        self._unreachable_escape_start: float = 0.0
        self._approach_best_dist: float | None = None
        self._last_dist_progress: float = 0.0
        self._approach_mob_attempts: int = 0
        self._approach_mob_best_dist: float | None = None
        self._approach_mob_start: float = 0.0
        self._approach_mob_slot: tuple[int, int] | None = None
        self._prev_enemies: list[Enemy] = []
        self._prev_frame_ts: float = -1e9
        self._prev_terrain_sig: tuple[int, ...] | None = None
        self._last_mob_click_xy: tuple[float, float] | None = None
        self._last_mob_click_sig: tuple[int, ...] | None = None
        self._pending_attack_xy: tuple[float, float] | None = None
        self._approach_start: float | None = None
        self._target_reached_melee: bool = False
        self._approach_last_tbox_xy: tuple[float, float] | None = None
        self._approach_target_moving: bool = False
        self._walk_box_seen: bool = False
        self._post_kill_loot_until: float = 0.0
        self._just_killed_at: float = -1e9
        self._player_evading: bool = False
        self._migration_start_ts: float = -1e9
        self._migration_start_odom: tuple[float, float] = (0.0, 0.0)
        self._breakout_last_progress: float = 0.0
        self._breakout_last_hp: float | None = None
        self._breakout_exhausted: bool = False
        self._cannot_leave_until: float = 0.0
        self._last_world_click_xy: tuple[float, float] | None = None
        self._approach_arrived_at: float = -1e9
        self._ptrain_engaging: bool = False
        self._ptrain_pack_since: float | None = None
        self._ptrain_clear_since: float | None = None
        self._ptrain_mp_fallback_farm: bool = False
        self._ptrain_mp_empty_since: float | None = None
        self._mp_pot_attempts: int = 0
        self._mp_pot_ref_mp: float | None = None
        self._skill2_on: bool = False
        self._skill2_toggle_at: float = -1e9
        self._unstick_skill2_until: float = -1e9

    @property
    def target_age_sec(self) -> float:
        return self._current_age

    @property
    def kills_estimate(self) -> int:
        return self._kills

    @property
    def walk_status(self) -> str:
        return self._walk_status

    @property
    def potions_used(self) -> int:
        return self._potions_used

    @property
    def exhaust_migrations(self) -> int:
        return self._exhaust_migrations

    @property
    def sword_strong(self) -> bool:
        return self._sword_strong

    @property
    def effective_farm_mode(self) -> bool:
        return bool(self.config.farm_mode or (self.config.ptrain_mode and self._ptrain_mp_fallback_farm))

    @property
    def ptrain_active(self) -> bool:
        return bool(self.config.ptrain_mode and not self.effective_farm_mode)

    @property
    def ptrain_farm_fallback(self) -> bool:
        return bool(self.config.ptrain_mode and self._ptrain_mp_fallback_farm)

    @property
    def ptrain_state(self) -> str:
        if not self.config.ptrain_mode:
            return ""
        if self._ptrain_mp_fallback_farm:
            return "farm_fallback"
        if self.config.farm_mode:
            return ""
        return "kill" if self._ptrain_engaging else "lure"

    @property
    def action_lock(self) -> str:
        if self._swap_step:
            return "sword_swap"
        if self._pk_fleeing and self._migrate_steps_left > 0:
            return "pk_flee"
        if self._breakout:
            return "breakout"
        if self._unreachable_fleeing and self._migrate_steps_left > 0:
            return "escape_unreachable"
        if self._migrate_steps_left > 0:
            return "migrate"
        if self._pending_walk_sig is not None:
            return "walk"
        return ""

    def note_click_completed(self, done_ts: float) -> None:
        """Chamado pelo loop apos o clique terminar no SO p/ ancorar o cooldown ao instante real do clique."""
        self._last_click = max(self._last_click, done_ts)
        if self._last_action_was_mob_click:
            self._last_mob_click_time = max(self._last_mob_click_time, done_ts)

    @staticmethod
    def _same_mob_slot(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
        return a is not None and b is not None and abs(a[0] - b[0]) <= 1 and abs(a[1] - b[1]) <= 1

    def _clear_walk_state(self) -> None:
        self._pending_walk_sig = None
        self._pending_walk_slot = None
        self._walk_peak_motion = 0.0
        self._last_walk_frame_sig = None
        self._walk_settle_sig = None
        self._walk_moving = False
        self._walk_last_move_time = -1e9
        self._walk_is_travel = False
        self._walk_box_seen = False
        self._consecutive_failed_walks = 0
        self._walk_status = ""

    def _finish_walk_track(self) -> None:
        self._pending_walk_sig = None
        self._walk_peak_motion = 0.0
        self._last_walk_frame_sig = None
        self._walk_settle_sig = None
        self._walk_moving = False
        self._walk_is_travel = False
        self._walk_box_seen = False

    def _check_walk_state(self, frame: FrameAnalysis, now: float) -> str:
        """Retorna 'idle' | 'walking' | 'arrived' | 'blocked' p/ a caminhada em andamento."""
        if self._pending_walk_sig is None:
            return "idle"
        m_frame = 0.0
        m_total = 0.0
        if frame.terrain_sig:
            m_total = terrain_motion(self._pending_walk_sig, frame.terrain_sig)
            m_recent = (
                terrain_motion(self._walk_settle_sig, frame.terrain_sig)
                if self._walk_settle_sig is not None
                else 0.0
            )
            m_frame = (
                terrain_motion(self._last_walk_frame_sig, frame.terrain_sig)
                if self._last_walk_frame_sig is not None
                else 0.0
            )
            self._walk_peak_motion = max(self._walk_peak_motion, m_total, m_recent, m_frame)
            self._last_walk_frame_sig = frame.terrain_sig
            if m_recent >= self.config.min_motion_score or m_frame >= self.config.min_motion_score:
                self._walk_moving = True
                self._walk_last_move_time = now
                self._walk_settle_sig = frame.terrain_sig
            elif not self._walk_moving and m_total >= self.config.min_motion_score:
                self._walk_moving = True
                self._walk_last_move_time = now
                self._walk_settle_sig = frame.terrain_sig

        elapsed = now - self._walk_click_time
        if frame.walk_box is not None and elapsed >= 0.04:
            self._walk_box_seen = True
        if self._walk_box_seen and frame.walk_box is None and elapsed >= 0.12:
            if m_frame >= self.config.min_motion_score:
                return "walking"
            if bool(frame.terrain_sig) and m_total < self.config.min_motion_score:
                return "blocked"
            if self._walk_moving or self._walk_peak_motion >= self.config.min_motion_score:
                return "arrived"
            return "blocked"

        verify_sec = (
            min(self.config.walk_verify_sec, 0.52)
            if (self._pending_walk_slot is None and not self._walk_box_seen)
            else self.config.walk_verify_sec
        )
        if elapsed < verify_sec:
            return "walking"
        if not self._walk_moving and self._walk_peak_motion < self.config.min_motion_score:
            return "blocked"
        max_walk = min(
            self.config.walk_max_sec,
            max(1.6, self._last_walk_step_tiles * 0.55 + 0.85),
        )
        if (now - self._walk_last_move_time) >= self.config.walk_settle_sec or elapsed >= max_walk:
            if not self._walk_box_seen and bool(frame.terrain_sig) and m_total < self.config.min_motion_score:
                return "blocked"
            return "arrived"
        return "walking"

    @staticmethod
    def _nearest_dir(vx: float, vy: float) -> int:
        best_d = 0
        best_dot = -1e9
        for d, (dx, dy) in enumerate(_WALK_DIRS):
            ulen = hypot(dx, dy) or 1.0
            dot = (vx * dx + vy * dy) / ulen
            if dot > best_dot:
                best_dot = dot
                best_d = d
        return best_d

    def _begin_walk_track(
        self, frame: FrameAnalysis, wx: float, wy: float, now: float, *, travel: bool = False
    ) -> None:
        cx, cy = frame.width / 2.0, frame.height / 2.0
        self._pending_walk_sig = frame.terrain_sig
        self._last_walk_frame_sig = frame.terrain_sig
        self._walk_settle_sig = frame.terrain_sig
        self._walk_peak_motion = 0.0
        self._walk_moving = False
        self._walk_last_move_time = now
        self._walk_is_travel = travel
        self._walk_box_seen = False
        self._last_walk_step_tiles = max(1.5, hypot(wx - cx, wy - cy) / max(1.0, frame.tile_px))
        self._walk_click_time = now
        self._last_click = now

    def _record_walk_advance(self, now: float) -> None:
        dx, dy = _WALK_DIRS[self._walk_dir_idx]
        ulen = hypot(dx, dy) or 1.0
        end_t = self._walk_last_move_time if self._walk_last_move_time > self._walk_click_time else now
        dt = max(0.4, min(2.0, end_t - self._walk_click_time))
        traveled = min(self._last_walk_step_tiles, max(1.8, dt * 3.8))
        self._odom_x += (dx / ulen) * traveled
        self._odom_y += (dy / ulen) * traveled
        self._visited_pts.append((self._odom_x, self._odom_y))
        if len(self._visited_pts) > 48:
            self._visited_pts.pop(0)

    def _block_dir(self, d: int, expiry: float, clear_dist: float = 3.5) -> None:
        self._blocked_dirs[d] = (expiry, self._odom_x, self._odom_y, clear_dist)

    def _prune_blocked_dirs(self, now: float) -> None:
        expired = [
            d
            for d, (exp, bx, by, cdist) in self._blocked_dirs.items()
            if exp <= now or hypot(self._odom_x - bx, self._odom_y - by) >= cdist
        ]
        for d in expired:
            del self._blocked_dirs[d]

    def _blacklist_slot(self, slot: tuple[int, int], expiry: float) -> None:
        self._blacklist[slot] = (expiry, self._odom_x, self._odom_y)

    def _prune_blacklist(self, now: float) -> None:
        expired = [
            k
            for k, (exp, bx, by) in self._blacklist.items()
            if exp <= now or hypot(self._odom_x - bx, self._odom_y - by) >= 2.5
        ]
        for k in expired:
            del self._blacklist[k]

    def _slot(self, x: float, y: float, frame: FrameAnalysis) -> tuple[int, int]:
        tile = max(1.0, frame.tile_px)
        return (
            round((x - frame.width / 2.0) / tile),
            round((y - frame.height / 2.0) / tile),
        )

    def _start_target(self, now: float, hp: float | None) -> None:
        self._had_target = True
        self._target_start = now
        self._last_progress = now
        self._last_hp = hp
        self._current_age = 0.0
        self._last_combat = now
        self._approach_start = None
        self._target_reached_melee = False
        self._approach_best_dist = None
        self._last_dist_progress = now
        self._approach_last_tbox_xy = None
        self._approach_target_moving = False

    def _advance_weapon_swap(self, frame: FrameAnalysis, now: float) -> Action | None:
        """Executa a troca de espada priorizando deteccao visual da espada de treino no HUD."""
        if self.effective_farm_mode and not self._swap_target_strong:
            self._swap_step = 0
            self._swap_target_xy = None
            return None

        if frame.training_sword_equipped is not None and frame.training_sword_equipped == (
            not self._swap_target_strong
        ):
            self._swap_step = 0
            self._swap_target_xy = None
            self._sword_strong = self._swap_target_strong
            if self._sword_strong:
                self._macro_equipped_strong = True
                self._strong_kill_progress = now
            else:
                self._macro_equipped_strong = False
            self._swap_next = now + 0.5
            return None

        t = frame.tile_px
        sx = int(frame.width - _SWORD_SLOT_DX * t)
        sy = int(frame.height - _SWORD_SLOT_DY * t)
        cx = int(sx - _SWORD_CELL_W * t)
        label = (
            "de farm"
            if (self._swap_target_strong and self.effective_farm_mode)
            else ("amarela (matar)" if self._swap_target_strong else "de treino")
        )

        cam_moved = bool(
            self._swap_pre_terrain_sig
            and frame.terrain_sig
            and terrain_motion(self._swap_pre_terrain_sig, frame.terrain_sig) >= self.config.min_motion_score
        )

        if self._swap_step == 1:
            if now < self._swap_next:
                return Action("none", reason="Trocando espada: verificando menu...")
            popup_found = (not self._swap_target_strong) and (frame.training_sword_popup_pos is not None)
            slot_disappeared = (
                self._swap_pre_training is not None
                and frame.training_sword_equipped is None
            )
            slot_sig_changed = (
                bool(frame.weapon_slot_sig and self._swap_pre_slot_sig)
                and weapon_patch_diff(self._swap_pre_slot_sig, frame.weapon_slot_sig) >= 8.0
            )
            has_sig = bool(frame.weapon_cell_sig and self._swap_pre_cell_sig)
            if popup_found or slot_disappeared or slot_sig_changed:
                menu_opened = True
                self._swap_slot_opened = bool(slot_disappeared or slot_sig_changed)
            elif cam_moved:
                self._swap_pre_terrain_sig = frame.terrain_sig
                self._swap_pre_cell_sig = frame.weapon_cell_sig
                menu_opened = False
            else:
                menu_opened = (not has_sig) or weapon_patch_diff(self._swap_pre_cell_sig, frame.weapon_cell_sig) >= 12.0
            if not menu_opened:
                if (now - self._swap_action_ts) < 0.85:
                    return Action("none", reason="Trocando espada: aguardando menu abrir...")
                if self._swap_retries < 2:
                    self._swap_retries += 1
                    self._swap_pre_slot_sig = frame.weapon_slot_sig
                    self._swap_pre_training = frame.training_sword_equipped
                    self._swap_action_ts = now
                    self._swap_next = now + 0.35
                    self._last_click = now
                    self._last_action_was_mob_click = False
                    return Action("hud_click", sx, sy, reason="Trocando espada: reabrindo menu")
                self._swap_step = 0
                self._swap_target_xy = None
                self._swap_slot_opened = False
                self._swap_missing_until = now + (2.5 if self._breakout else 10.0)
                return Action("none", reason="Troca falhou: menu não abriu")

            self._swap_step = 2
            self._swap_retries = 0
            self._swap_target_xy = frame.training_sword_popup_pos if not self._swap_target_strong else None
            tx, ty = self._swap_target_xy or (cx, sy)
            self._swap_pre_equip_slot_sig = frame.weapon_slot_sig
            self._swap_open_cell_sig = frame.weapon_cell_sig
            self._swap_pre_terrain_sig = frame.terrain_sig
            self._swap_action_ts = now
            self._swap_next = now + 0.35
            self._last_click = now
            self._last_action_was_mob_click = False
            return Action("hud_click", tx, ty, reason=f"Equipando espada {label}")

        if self._swap_step == 2:
            if now < self._swap_next:
                return Action("none", reason="Trocando espada: verificando troca...")
            has_sig = bool(frame.weapon_slot_sig and self._swap_pre_equip_slot_sig)
            if frame.training_sword_equipped is not None:
                equipped = frame.training_sword_equipped == (not self._swap_target_strong)
            else:
                slot_changed = has_sig and weapon_patch_diff(self._swap_pre_equip_slot_sig, frame.weapon_slot_sig) >= 6.0
                if cam_moved:
                    self._swap_pre_terrain_sig = frame.terrain_sig
                    equipped = (not has_sig) or slot_changed
                else:
                    cell_closed = (
                        bool(frame.weapon_cell_sig and self._swap_open_cell_sig)
                        and weapon_patch_diff(self._swap_open_cell_sig, frame.weapon_cell_sig) >= 12.0
                    )
                    equipped = (not has_sig) or slot_changed or cell_closed
            if not equipped:
                if (now - self._swap_action_ts) < 0.85:
                    return Action("none", reason="Trocando espada: confirmando arma...")
                if self._swap_retries < 2:
                    self._swap_retries += 1
                    self._swap_action_ts = now
                    self._swap_next = now + 0.35
                    self._last_click = now
                    self._last_action_was_mob_click = False
                    if not self._swap_target_strong:
                        if frame.training_sword_popup_pos is not None:
                            self._swap_target_xy = frame.training_sword_popup_pos
                            tx, ty = self._swap_target_xy
                            return Action("hud_click", tx, ty, reason=f"Trocando espada: tentando equipar {label}")
                        if frame.training_sword_equipped is False:
                            self._swap_step = 1
                            self._swap_target_xy = None
                            self._swap_pre_cell_sig = frame.weapon_cell_sig
                            self._swap_pre_slot_sig = frame.weapon_slot_sig
                            self._swap_pre_training = frame.training_sword_equipped
                            self._swap_slot_opened = False
                            self._swap_pre_terrain_sig = frame.terrain_sig
                            return Action("hud_click", sx, sy, reason="Trocando espada: reabrindo p/ espada de treino")
                    elif self._swap_slot_opened and frame.training_sword_equipped is True:
                        self._swap_step = 1
                        self._swap_target_xy = None
                        self._swap_pre_cell_sig = frame.weapon_cell_sig
                        self._swap_pre_slot_sig = frame.weapon_slot_sig
                        self._swap_pre_training = frame.training_sword_equipped
                        self._swap_slot_opened = False
                        self._swap_pre_terrain_sig = frame.terrain_sig
                        return Action("hud_click", sx, sy, reason="Trocando espada: reabrindo p/ espada amarela")
                    tx, ty = self._swap_target_xy or (cx, sy)
                    return Action("hud_click", tx, ty, reason=f"Trocando espada: tentando equipar {label}")
                if (
                    not self._swap_target_strong
                    and frame.training_sword_equipped is False
                    and frame.training_sword_popup_pos is None
                ):
                    self._swap_step = 0
                    self._swap_target_xy = None
                    self._swap_missing_until = now + 15.0
                    return Action("none", reason="Troca falhou: espada de treino não encontrada")
                self._swap_step = 3
                self._swap_target_xy = None
                self._swap_action_ts = now
                self._swap_next = now + 0.35
                self._last_click = now
                self._last_action_was_mob_click = False
                return Action("hud_click", sx, sy, reason="Troca falhou: fechando menu de armas")

            self._swap_step = 0
            self._swap_target_xy = None
            self._sword_strong = self._swap_target_strong
            if self._sword_strong:
                self._macro_equipped_strong = True
                self._strong_kill_progress = now
            else:
                self._macro_equipped_strong = False
            self._swap_next = now + 0.5
            return None

        # _swap_step == 3: aguardando fechamento do menu apos falha de troca
        if now < self._swap_next:
            return Action("none", reason="Fechando menu de armas...")
        self._swap_step = 0
        self._swap_target_xy = None
        self._swap_slot_opened = False
        self._swap_missing_until = now + (2.5 if self._breakout else 10.0)
        return Action("none", reason="Menu de armas fechado")

    def _step_weapon_swap(self, frame: FrameAnalysis, now: float, *, want_strong: bool) -> Action | None:
        """Inicia a troca de espada priorizando deteccao visual da espada de treino (intransponivel ate concluir)."""
        if self._swap_step:
            return self._advance_weapon_swap(frame, now)
        if frame.training_sword_equipped is not None:
            self._sword_strong = not frame.training_sword_equipped
            if frame.training_sword_equipped:
                self._macro_equipped_strong = False
        if self.effective_farm_mode:
            if not want_strong or self.config.mode != "melee" or frame.training_sword_equipped is not True:
                return None
        enforce_farm = (
            self.effective_farm_mode
            and self.config.mode == "melee"
            and want_strong
            and frame.training_sword_equipped is True
        )
        enforce_training = (
            not self.effective_farm_mode
            and self.config.mode == "melee"
            and not want_strong
            and frame.training_sword_equipped is False
        )
        sword_feature_on = (
            self.config.strong_sword
            or self._macro_equipped_strong
            or enforce_training
            or enforce_farm
        )
        if not self._sword_strong and not want_strong:
            self._macro_equipped_strong = False
        need_swap = (
            sword_feature_on
            and (self._sword_strong != want_strong)
            and (now >= self._swap_missing_until)
            and (now >= self._swap_next)
        )
        if not need_swap:
            return None
        self._clear_walk_state()
        t = frame.tile_px
        sx = int(frame.width - _SWORD_SLOT_DX * t)
        sy = int(frame.height - _SWORD_SLOT_DY * t)
        self._swap_step = 1
        self._swap_target_strong = want_strong
        self._swap_target_xy = None
        self._swap_retries = 0
        self._swap_pre_cell_sig = frame.weapon_cell_sig
        self._swap_pre_slot_sig = frame.weapon_slot_sig
        self._swap_pre_training = frame.training_sword_equipped
        self._swap_slot_opened = False
        self._swap_pre_terrain_sig = frame.terrain_sig
        self._swap_action_ts = now
        self._swap_next = now + 0.35
        self._last_click = now
        self._last_action_was_mob_click = False
        return Action("hud_click", sx, sy, reason="Trocando espada: abrindo armas")

    def _try_loot_hand(self, frame: FrameAnalysis, now: float, *, post_kill: bool = False) -> Action | None:
        min_click_gap = 0.04 if post_kill else 0.35
        if (
            frame.loot_button is None
            or not self.config.auto_loot
            or self._pk_fleeing
            or self._breakout
            or self._migrate_steps_left > 0
            or self._pending_walk_sig is not None
            or now < self._loot_pause_until
            or (now - self._last_loot_click) < 0.55
            or (now - self._last_click) < min_click_gap
        ):
            return None
        lx, ly = frame.loot_button
        self._last_loot_click = now
        self._post_kill_loot_until = 0.0
        self._loot_clicks_streak += 1
        if self._loot_clicks_streak >= 6:
            self._loot_pause_until = now + 8.0
            self._loot_clicks_streak = 0
        self._walk_status = ""
        return Action("hud_click", lx, ly, reason="Coletando loot (mão)")

    def step(self, frame: FrameAnalysis, now: float, *, real_now: float | None = None) -> Action:
        act = self._step_inner(frame, now, real_now=real_now)
        if act.kind == "click":
            self._last_world_click_xy = (float(act.x), float(act.y))
        return act

    def _step_inner(self, frame: FrameAnalysis, now: float, *, real_now: float | None = None) -> Action:
        if frame.is_black_frame:
            return Action("none", reason="Tela preta (verifique captura)")

        if frame.reconnect_button is not None or frame.back_button is not None:
            self._hud_lost_frames = 0
            self._hud_lost_since = None
            self._had_target = False
            self._strong_kill_active = False
            self._target_lost_frames = 0
            self._last_target_slot = None
            self._last_target_xy = None
            self._pending_attack_slot = None
            self._pending_attack_clicks = 0
            self._pending_attack_hp = None
            self._pending_attack_xy = None
            self._slot_click_counts.clear()
            self._last_mob_click_slot = None
            self._last_mob_click_xy = None
            self._last_mob_click_sig = None
            self._last_mob_click_time = -1e9
            self._last_mob_click_dist = 0.0
            self._last_action_was_mob_click = False
            self._post_kill_loot_until = 0.0
            self._just_killed_at = -1e9
            self._pk_fleeing = False
            self._pk_breakout = False
            self._pk_last_seen = -1e9
            self._pk_flee_start = -1e9
            self._swap_step = 0
            self._swap_target_xy = None
            self._spawn_grace.clear()
            self._unreachable_fleeing = False
            self._approach_start = None
            self._target_reached_melee = False
            self._approach_best_dist = None
            self._approach_last_tbox_xy = None
            self._approach_target_moving = False
            self._approach_mob_attempts = 0
            self._approach_mob_best_dist = None
            self._approach_mob_slot = None
            self._prev_enemies = []
            self._prev_frame_ts = -1e9
            self._prev_terrain_sig = None
            self._approach_arrived_at = -1e9
            self._ptrain_engaging = False
            self._ptrain_pack_since = None
            self._ptrain_clear_since = None
            self._clear_walk_state()
            if frame.reconnect_button is not None:
                self._breakout = False
                self._migrate_steps_left = 0
                self._player_evading = False
                self._breakout_exhausted = False
                self._last_world_click_xy = None
                if (now - self._last_reconnect) >= 3.5:
                    self._last_reconnect = now
                    self._last_click = now
                    rx, ry = frame.reconnect_button
                    return Action("hud_click", rx, ry, reason="Desconectado -> clicando em Reconectar")
                return Action("none", reason="Desconectado -> aguardando reconexão...")
            is_player_modal = bool(getattr(frame, "player_menu_open", False))
            if is_player_modal:
                if self._last_world_click_xy is not None:
                    px_c, py_c = self._last_world_click_xy
                    self._blacklist_slot(self._slot(px_c, py_c, frame), now + 45.0)
                    p_dir = self._nearest_dir(px_c - frame.width / 2.0, py_c - frame.height / 2.0)
                    self._heading_dir = (p_dir + 4) % 8
                    self._block_dir(p_dir, now + 18.0, clear_dist=5.0)
                    self._last_world_click_xy = None
                if not self._breakout and now >= self._cannot_leave_until:
                    if not self._player_evading or self._migrate_steps_left <= 0:
                        self._player_evading = True
                        self._migration_start_ts = now
                        self._migration_start_odom = (self._odom_x, self._odom_y)
                        self._breakout_exhausted = False
                    self._migrate_steps_left = max(self._migrate_steps_left, max(1, self.config.migrate_steps))
                if (now - self._last_back_click) >= 1.5:
                    self._last_back_click = now
                    self._last_click = now
                    bx, by = frame.back_button
                    return Action("hud_click", bx, by, reason="Menu de player -> fechando p/ trocar de spot")
                return Action("none", reason="Menu de player -> aguardando fechar...")
            if not self._player_evading:
                self._breakout = False
                self._migrate_steps_left = 0
            if (now - self._last_back_click) >= 1.5:
                self._last_back_click = now
                self._last_click = now
                bx, by = frame.back_button
                return Action("hud_click", bx, by, reason="Tela desconectado/longe -> clicando em Voltar")
            return Action("none", reason="Tela desconectado/longe -> aguardando voltar...")

        if getattr(frame, "is_dead_screen", False):
            self._hud_lost_frames = 0
            self._hud_lost_since = None
            self._had_target = False
            self._strong_kill_active = False
            self._swap_step = 0
            self._swap_target_xy = None
            self._migrate_steps_left = 0
            self._breakout = False
            self._pk_fleeing = False
            self._pk_breakout = False
            self._player_evading = False
            self._unreachable_fleeing = False
            self._slot_click_counts.clear()
            self._clear_walk_state()
            return Action("none", reason="Personagem morreu! (tela Respawn)", alert=True)

        if not frame.hud_present:
            self._skill2_on = False
            self._unstick_skill2_until = -1e9
            if self._hud_lost_since is None:
                self._hud_lost_since = now
            self._hud_lost_frames += 1
            if self._hud_lost_frames >= 8 and (now - self._hud_lost_since) >= 3.0:
                return Action("none", reason="HUD ausente (desconectado/mapa aberto?)", alert=True)
        else:
            self._hud_lost_frames = 0
            self._hud_lost_since = None
            s2_hud = getattr(frame, "skill2_active", None)
            if s2_hud is not None and (now - self._skill2_toggle_at) >= 0.35:
                self._skill2_on = bool(s2_hud)

        # Troca de espada em andamento e intransponivel: nenhuma outra acao passa por cima ate terminar.
        if self._swap_step:
            swap_pending = self._advance_weapon_swap(frame, now)
            if swap_pending is not None:
                return swap_pending

        if frame.loot_button is None:
            self._loot_clicks_streak = 0
            self._loot_pause_until = 0.0

        if self._last_combat is None:
            self._last_combat = now

        if frame.player_hp > self.config.panic_hp + 0.08:
            self._panic_pots = 0

        if not self.config.alert_on_pk:
            if self._pk_fleeing or self._pk_breakout:
                was_pk_flee = self._pk_fleeing
                was_pk_breakout = self._pk_breakout
                self._pk_fleeing = False
                self._pk_breakout = False
                self._pk_last_seen = -1e9
                self._pk_flee_start = -1e9
                if was_pk_flee:
                    self._migrate_steps_left = 0
                    self._blocked_dirs.clear()
                    self._clear_walk_state()
                if was_pk_breakout:
                    self._breakout = False
                    self._breakout_steps = 0
        elif frame.danger_pk:
            self._pk_last_seen = now
            if (
                self.config.auto_hp
                and frame.player_hp <= max(self.config.hp_threshold, 0.70)
                and (now - self._last_potion) >= self.config.potion_cooldown
            ):
                self._last_potion = now
                self._potions_used += 1
                if frame.player_hp <= self.config.panic_hp:
                    self._panic_pots += 1
                return Action(
                    "key",
                    scancode=SC_E,
                    reason=f"PK! Auto-HP ({frame.player_hp:.0%})",
                    alert=True,
                )
            if not (self._breakout and self._pk_breakout):
                if not self._pk_fleeing:
                    self._pk_flee_start = now
                    self._pk_flee_start_odom = (self._odom_x, self._odom_y)
                    self._migration_start_ts = now
                    self._migration_start_odom = (self._odom_x, self._odom_y)
                if self._migrate_steps_left < 4:
                    self._migrate_steps_left = 4
                self._had_target = False
                self._pk_fleeing = True
                self._unreachable_fleeing = False
                self._breakout = False

        if (
            self.config.auto_hp
            and frame.player_hp <= self.config.panic_hp
            and self._panic_pots >= 2
        ):
            if (now - self._last_potion) >= self.config.potion_cooldown:
                self._last_potion = now
                self._potions_used += 1
                self._panic_pots += 1
                return Action(
                    "key",
                    scancode=SC_E,
                    reason="EMERGÊNCIA: HP crítico / sem poção!",
                    alert=True,
                )
            return Action(
                "none",
                reason="EMERGÊNCIA: HP crítico! Pausando ataque",
                alert=True,
            )

        if (
            self.config.auto_hp
            and frame.player_hp <= self.config.hp_threshold
            and (now - self._last_potion) >= self.config.potion_cooldown
        ):
            self._last_potion = now
            self._potions_used += 1
            if frame.player_hp <= self.config.panic_hp:
                self._panic_pots += 1
            return Action("key", scancode=SC_E, reason=f"Auto-HP ({frame.player_hp:.0%})")

        if not self.config.ptrain_mode:
            self._ptrain_engaging = False
            self._ptrain_pack_since = None
            self._ptrain_clear_since = None
            self._ptrain_mp_fallback_farm = False
            self._ptrain_mp_empty_since = None
            self._mp_pot_attempts = 0
            self._mp_pot_ref_mp = None

        if self.ptrain_active:
            mp_recovered = (
                (self._mp_pot_ref_mp is not None and frame.player_mp >= self._mp_pot_ref_mp + 0.04)
                or frame.player_mp > max(self.config.mp_threshold, self.config.ptrain_mp_low) + 0.08
            )
            if mp_recovered:
                self._mp_pot_attempts = 0
                self._mp_pot_ref_mp = None
                self._ptrain_mp_empty_since = None
            elif self.config.auto_mp:
                if (
                    frame.player_mp <= self.config.ptrain_mp_low
                    and self._mp_pot_attempts >= max(1, self.config.ptrain_mp_fail_limit)
                    and (now - self._last_potion) >= min(self.config.potion_cooldown, 1.2)
                ):
                    self._ptrain_mp_fallback_farm = True
                    self._ptrain_engaging = False
                    self._ptrain_pack_since = None
                    self._ptrain_clear_since = None
                    self._clear_walk_state()
            else:
                if frame.player_mp <= self.config.ptrain_mp_low:
                    if self._ptrain_mp_empty_since is None:
                        self._ptrain_mp_empty_since = now
                    elif (now - self._ptrain_mp_empty_since) >= 2.0:
                        self._ptrain_mp_fallback_farm = True
                        self._ptrain_engaging = False
                        self._ptrain_pack_since = None
                        self._ptrain_clear_since = None
                        self._clear_walk_state()
                else:
                    self._ptrain_mp_empty_since = None

        if (
            self.config.auto_mp
            and not (self._ptrain_mp_fallback_farm and frame.player_mp <= self.config.ptrain_mp_low)
            and frame.player_mp <= self.config.mp_threshold
            and (now - self._last_potion) >= self.config.potion_cooldown
        ):
            self._last_potion = now
            self._potions_used += 1
            if self.ptrain_active:
                if self._mp_pot_ref_mp is None or frame.player_mp < self._mp_pot_ref_mp:
                    self._mp_pot_ref_mp = frame.player_mp
                self._mp_pot_attempts += 1
            return Action("key", scancode=SC_W, reason=f"Auto-MP ({frame.player_mp:.0%})")

        max_range = 1.85 if self.config.mode == "melee" else 4.60

        prev_enemies = self._prev_enemies
        prev_frame_ts = self._prev_frame_ts
        prev_terrain_sig = self._prev_terrain_sig
        self._prev_enemies = list(frame.enemies)
        self._prev_frame_ts = now
        self._prev_terrain_sig = frame.terrain_sig

        camera_still = (
            not frame.terrain_sig
            or not prev_terrain_sig
            or terrain_motion(prev_terrain_sig, frame.terrain_sig) < self.config.min_motion_score * 0.85
        )

        if not camera_still:
            self._spawn_grace.clear()
        else:
            expired_spawn = [k for k, exp in self._spawn_grace.items() if exp <= now]
            for k in expired_spawn:
                del self._spawn_grace[k]
            if prev_frame_ts > -1e8:
                for e_vis in frame.enemies:
                    if e_vis.hp_pct >= 0.90 and not any(
                        hypot(e_vis.x - pe.x, e_vis.y - pe.y) <= frame.tile_px * 0.85
                        for pe in prev_enemies
                    ):
                        self._spawn_grace.setdefault(self._slot(e_vis.x, e_vis.y, frame), now + 3.2)

        def _max_uninteractable_clicks(sl: tuple[int, int] | None) -> int:
            return 4 if (sl is not None and self._spawn_grace.get(sl, 0.0) > now) else 2

        def _is_cardinal_melee(e: Enemy) -> bool:
            diag = (
                abs(e.x - frame.width / 2.0) >= frame.tile_px * 0.62
                and abs(e.y - frame.height / 2.0) >= frame.tile_px * 0.62
            )
            return e.dist_tiles <= 1.75 and (self.config.mode != "melee" or not diag)

        def _match_target_enemy() -> Enemy | None:
            if frame.target_box is None:
                return None
            tx = (frame.target_box[0] + frame.target_box[2]) / 2.0
            ty = (frame.target_box[1] + frame.target_box[3]) / 2.0
            best_e: Enemy | None = None
            best_d = frame.tile_px * 0.75
            for cand_e in frame.enemies:
                d = hypot(cand_e.x - tx, cand_e.y - ty)
                bar_aligned = (
                    (cand_e.bar_bbox[0] - 8) <= tx <= (cand_e.bar_bbox[2] + 8)
                    and 0.0 <= (ty - cand_e.bar_bbox[3]) <= frame.tile_px * 1.05
                )
                if d <= best_d or bar_aligned:
                    eff_d = min(d, frame.tile_px * 0.35) if bar_aligned else d
                    if eff_d <= best_d:
                        best_d = eff_d
                        best_e = cand_e
            return best_e

        def _aim_point(e: Enemy, *, for_walk: bool = False) -> tuple[int, int]:
            # So antecipa o clique quando a camera esta parada, dentro do hitbox do proprio mob e sem parear outro mob
            dt = now - prev_frame_ts
            if camera_still and 0.04 <= dt <= 0.55 and prev_enemies:
                tile = max(1.0, frame.tile_px)
                min_move = max(4.0, tile * 0.08)
                best_pe: Enemy | None = None
                best_d = min(tile * 0.85, tile * (0.28 + 3.0 * dt))
                for pe in prev_enemies:
                    if abs(pe.hp_pct - e.hp_pct) > 0.25:
                        continue
                    d = hypot(e.x - pe.x, e.y - pe.y)
                    if not (min_move <= d < best_d):
                        continue
                    if any(
                        e_other is not e
                        and hypot(e_other.x - pe.x, e_other.y - pe.y) < min(d * 0.65, tile * 0.35)
                        for e_other in frame.enemies
                    ):
                        continue
                    best_d = d
                    best_pe = pe
                if best_pe is not None:
                    vx = (e.x - best_pe.x) / dt
                    vy = (e.y - best_pe.y) / dt
                    speed = hypot(vx, vy)
                    if tile * 0.45 <= speed <= tile * 5.0:
                        frame_age = max(0.0, real_now - now) if real_now is not None else 0.0
                        lead_sec = min(0.20, 0.12 + frame_age) if real_now is not None else 0.16
                        dx, dy = vx * lead_sec, vy * lead_sec
                        max_lead = tile * 0.24
                        ld = hypot(dx, dy)
                        if ld > max_lead:
                            scale = max_lead / ld
                            dx *= scale
                            dy *= scale
                        px, py = int(round(e.x + dx)), int(round(e.y + dy))
                        if is_safe_game_point(
                            px, py, frame.width, frame.height, frame.tile_px, for_walk=for_walk
                        ):
                            return px, py
            return e.x, e.y

        def _mob_evaded_click(e: Enemy) -> bool:
            if self._last_mob_click_xy is None:
                return False
            tile = max(1.0, frame.tile_px)
            cx, cy = frame.width / 2.0, frame.height / 2.0
            lx, ly = self._last_mob_click_xy
            cam_moved = (
                self._last_mob_click_sig is not None
                and bool(frame.terrain_sig)
                and terrain_motion(self._last_mob_click_sig, frame.terrain_sig) >= self.config.min_motion_score
            )
            if not cam_moved:
                moved_px = hypot(e.x - lx, e.y - ly)
                if moved_px < tile * 0.48:
                    return False
                last_dist = hypot(lx - cx, ly - cy) / tile
                return e.dist_tiles >= last_dist - 0.25 or moved_px >= tile * 1.15
            # Com a camera andando em direcao ao clique, so considera desvio se o mob saiu lateralmente do raio
            vx, vy = lx - cx, ly - cy
            vlen = hypot(vx, vy)
            if vlen < tile * 0.45:
                return False
            ux, uy = vx / vlen, vy / vlen
            rx, ry = e.x - cx, e.y - cy
            perp = abs(rx * uy - ry * ux)
            fwd = rx * ux + ry * uy
            return perp >= tile * 0.85 or fwd < -tile * 0.25

        def _is_same_chased_mob(e: Enemy) -> bool:
            if self._same_mob_slot(self._slot(e.x, e.y, frame), self._last_mob_click_slot):
                return True
            if (not camera_still or frame.walk_box is not None) and self._last_mob_click_xy is not None:
                tile = max(1.0, frame.tile_px)
                cx, cy = frame.width / 2.0, frame.height / 2.0
                vx, vy = self._last_mob_click_xy[0] - cx, self._last_mob_click_xy[1] - cy
                vlen = hypot(vx, vy)
                if vlen >= tile * 0.45:
                    ux, uy = vx / vlen, vy / vlen
                    rx, ry = e.x - cx, e.y - cy
                    perp = abs(rx * uy - ry * ux)
                    fwd = rx * ux + ry * uy
                    if (
                        perp < tile * 0.80
                        and fwd > -tile * 0.15
                        and e.dist_tiles <= self._last_mob_click_dist + 0.75
                    ):
                        return True
            return False

        self._prune_blacklist(now)
        self._prune_blocked_dirs(now)

        player_pts = getattr(frame, "player_points", ())

        def _overlaps_player(x: float, y: float, rad_tiles: float = 0.55) -> bool:
            return bool(player_pts) and any(
                hypot(x - px_p, y - py_p) < frame.tile_px * rad_tiles for px_p, py_p in player_pts
            )

        def _sort_enemies(pool_list: list[Enemy]) -> None:
            def _melee_rank(e: Enemy) -> int:
                return 0 if (self.config.mode != "melee" or _is_cardinal_melee(e)) else 1

            if self.config.target_priority == "max_hp":
                pool_list.sort(key=lambda e: (_melee_rank(e), round(e.dist_tiles, 1), -e.hp_pct))
            else:
                pool_list.sort(key=lambda e: (_melee_rank(e), round(e.dist_tiles, 1), e.hp_pct))

        def _pick_other(exclude_slot: tuple[int, int] | None) -> Enemy | None:
            candidates = [
                e
                for e in frame.enemies
                if e.dist_tiles <= max_range
                and not _overlaps_player(e.x, e.y, 0.55)
                and self._slot(e.x, e.y, frame) != exclude_slot
                and self._slot(e.x, e.y, frame) not in self._blacklist
            ]
            if not candidates:
                return None
            _sort_enemies(candidates)
            return candidates[0]

        def _forward_priority_dirs() -> tuple[list[int], list[int]]:
            # Prioriza frente (0), diagonais frontais (+-45) e curvas de corredor (+-90);
            # bloqueia as 3 direcoes traseiras (+-135 e 180) a menos que seja beco sem saida real.
            h = self._heading_dir
            s = self._turn_sign
            front_and_sides = [
                h,
                (h + s) % 8,
                (h - s) % 8,
                (h + 2 * s) % 8,
                (h - 2 * s) % 8,
            ]
            back = [
                (h + 3 * s) % 8,
                (h - 3 * s) % 8,
                (h + 4) % 8,
            ]
            return front_and_sides, back

        def _is_point_behind_wall(tx: float, ty: float) -> bool:
            if not frame.blocked_points:
                return False
            cx, cy = frame.width / 2.0, frame.height / 2.0
            vx, vy = tx - cx, ty - cy
            dist = hypot(vx, vy)
            if dist <= frame.tile_px * 1.1:
                return False
            len_sq = vx * vx + vy * vy
            max_perp = frame.tile_px * 0.42
            for bx, by in frame.blocked_points:
                if hypot(bx - cx, by - cy) >= dist - frame.tile_px * 0.45:
                    continue
                if any(hypot(bx - e2.x, by - e2.y) < frame.tile_px * 0.65 for e2 in frame.enemies):
                    continue
                t = ((bx - cx) * vx + (by - cy) * vy) / len_sq
                if 0.0 < t < 0.88:
                    if hypot(bx - (cx + t * vx), by - (cy + t * vy)) <= max_perp:
                        return True
            return False

        def _is_walk_ray_blocked_by_enemy(tx: float, ty: float) -> bool:
            if not frame.enemies:
                return False
            cx, cy = frame.width / 2.0, frame.height / 2.0
            vx, vy = tx - cx, ty - cy
            len_sq = vx * vx + vy * vy
            if len_sq < 1.0:
                return False
            tile = max(1.0, frame.tile_px)
            max_perp = tile * 0.55
            for e2 in frame.enemies:
                if e2.dist_tiles > 2.2:
                    continue
                if hypot(tx - e2.x, ty - e2.y) <= max_perp:
                    return True
                t = ((e2.x - cx) * vx + (e2.y - cy) * vy) / len_sq
                if 0.0 < t < 1.0:
                    if hypot(e2.x - (cx + t * vx), e2.y - (cy + t * vy)) <= max_perp:
                        return True
            if abs(vx) >= tile * 0.45 and abs(vy) >= tile * 0.45:
                hx_p = cx + (tile if vx > 0 else -tile)
                hy_p = cy + (tile if vy > 0 else -tile)
                h_blocked = any(hypot(e2.x - hx_p, e2.y - cy) <= max_perp for e2 in frame.enemies if e2.dist_tiles <= 1.55) or any(
                    hypot(bx - hx_p, by - cy) <= tile * 0.65 for bx, by in frame.blocked_points
                )
                v_blocked = any(hypot(e2.x - cx, e2.y - hy_p) <= max_perp for e2 in frame.enemies if e2.dist_tiles <= 1.55) or any(
                    hypot(bx - cx, by - hy_p) <= tile * 0.65 for bx, by in frame.blocked_points
                )
                if h_blocked and v_blocked:
                    return True
            return False

        def _emit_safe_walk(status_prefix: str = "", alert: bool = False) -> Action:
            self._prune_blocked_dirs(now)

            cx = frame.width / 2.0
            cy = frame.height / 2.0
            tile = max(1.0, frame.tile_px)
            step_px = self.config.walk_step_tiles * tile
            x_min, y_min, x_max, y_max = SAFE_WALK_BOUNDS
            min_wx, max_wx = int(frame.width * (x_min + 0.01)), int(frame.width * (x_max - 0.01))
            min_wy, max_wy = int(frame.height * (y_min + 0.01)), int(frame.height * (y_max - 0.01))

            had_walk_map = bool(frame.walk_points)
            walk_map = {d: (wx, wy) for d, wx, wy in frame.walk_points}

            all_front, all_back = _forward_priority_dirs()
            front_sides = [d for d in all_front if d in walk_map] if had_walk_map else list(all_front)
            back_dirs = [d for d in all_back if d in walk_map] if had_walk_map else list(all_back)

            unblocked_front = [d for d in front_sides if d not in self._blocked_dirs]
            unblocked_back = [d for d in back_dirs if d not in self._blocked_dirs]
            openness_map = dict(frame.walk_openness)
            use_short_fallback = False
            front_is_deadend = False
            if unblocked_front and unblocked_back and openness_map and self.config.nav_mode != "circuit":
                max_front_open = max((openness_map.get(d, 0) for d in unblocked_front), default=0)
                max_back_open = max((openness_map.get(d, 0) for d in unblocked_back), default=0)
                if max_front_open <= 2 and max_back_open >= 6:
                    front_is_deadend = True
            if unblocked_front and not front_is_deadend:
                candidates = unblocked_front
                used_deadend_reverse = False
            elif unblocked_back:
                candidates = unblocked_back
                used_deadend_reverse = True
            elif had_walk_map and walk_map and self._migrate_steps_left <= 0:
                # Todas as direcoes do walk_map falharam (ex.: quina/corredor de 1 tile): tenta passo curto (~1 tile) nas livres
                unblocked_any = [d for d in (all_front + all_back) if d not in self._blocked_dirs]
                if unblocked_any:
                    candidates = unblocked_any
                    use_short_fallback = True
                    used_deadend_reverse = False
                else:
                    candidates = front_sides + back_dirs
                    used_deadend_reverse = False
            else:
                candidates = front_sides + back_dirs
                used_deadend_reverse = bool(back_dirs)

            def _collect_entries(
                cand_dirs: list[int], *, short_step: bool, ignore_blocked_pts: bool = False
            ) -> list[tuple[int, int, int, float]]:
                entries: list[tuple[int, int, int, float]] = []
                short_px = max(tile * 0.92, min(step_px, tile * 0.95))
                for candidate_idx in cand_dirs:
                    if not short_step and candidate_idx in walk_map:
                        wx, wy = walk_map[candidate_idx]
                    else:
                        dx, dy = _WALK_DIRS[candidate_idx]
                        dist_px = short_px if short_step else step_px
                        wx = max(min_wx, min(max_wx, int(cx + dx * dist_px)))
                        wy = max(min_wy, min(max_wy, int(cy + dy * dist_px)))
                    if not is_safe_game_point(
                        wx, wy, frame.width, frame.height, frame.tile_px, for_walk=True
                    ):
                        continue
                    if _overlaps_player(wx, wy, 0.72):
                        continue
                    if frame.stair_points:
                        stair_rad = tile * 0.72
                        if any(hypot(wx - sx, wy - sy) < stair_rad for sx, sy in frame.stair_points):
                            continue
                    if not ignore_blocked_pts and (short_step or not walk_map):
                        blk_rad = tile * (0.46 if short_step else 0.75)
                        if any(hypot(wx - bx, wy - by) < blk_rad for bx, by in frame.blocked_points):
                            continue
                        if _is_point_behind_wall(wx, wy):
                            continue
                        if _is_walk_ray_blocked_by_enemy(wx, wy):
                            continue
                    reach_tiles = hypot(wx - cx, wy - cy) / tile
                    entries.append((candidate_idx, wx, wy, reach_tiles))
                return entries

            valid_entries = _collect_entries(candidates, short_step=use_short_fallback)
            if not valid_entries and not use_short_fallback and not walk_map and frame.blocked_points:
                valid_entries = _collect_entries(candidates, short_step=True)
            if not valid_entries and use_short_fallback:
                valid_entries = _collect_entries(
                    candidates, short_step=True, ignore_blocked_pts=True
                )
                if not valid_entries:
                    valid_entries = _collect_entries(
                        front_sides + back_dirs, short_step=False, ignore_blocked_pts=True
                    )

            if not valid_entries:
                return Action("none", reason="Procurando chão livre...", alert=alert)

            hx_raw, hy_raw = _WALK_DIRS[self._heading_dir]
            hlen = hypot(hx_raw, hy_raw) or 1.0
            hx, hy = hx_raw / hlen, hy_raw / hlen
            pts = self._visited_pts[:-1] if len(self._visited_pts) > 1 else self._visited_pts
            ax, ay = self._visited_pts[0]
            cur_origin_dist = hypot(self._odom_x - ax, self._odom_y - ay)
            max_open = max(openness_map.values(), default=0)

            def _score_entry(entry: tuple[int, int, int, float]) -> float:
                d_idx, _, _, reach_tiles = entry
                dx_raw, dy_raw = _WALK_DIRS[d_idx]
                dlen = hypot(dx_raw, dy_raw) or 1.0
                ux, uy = dx_raw / dlen, dy_raw / dlen
                fdot = ux * hx + uy * hy
                if self.config.nav_mode == "circuit" and self._migrate_steps_left <= 0:
                    return 2.5 * fdot
                open_bonus = 0.0
                deadend_pen = 0.0
                if openness_map:
                    op = openness_map.get(d_idx, 0)
                    open_bonus = 0.16 * min(op, 18)
                    if op <= 2 and max_open >= 6:
                        deadend_pen = -2.6
                cramp = -3.0 if (d_idx in walk_map and reach_tiles < 1.85) else 0.0
                if self._unreachable_fleeing:
                    return 3.0 * fdot + 0.8 * min(reach_tiles, 5.0) + cramp + open_bonus + deadend_pen
                px_o = self._odom_x + ux * 4.5
                py_o = self._odom_y + uy * 4.5
                min_d = min(hypot(px_o - vx, py_o - vy) for vx, vy in pts)
                outward = hypot(px_o - ax, py_o - ay) - cur_origin_dist
                return 2.2 * fdot + 0.45 * min(min_d, 12.0) + 0.35 * outward + cramp + open_bonus + deadend_pen

            candidate_idx, wx, wy, _ = max(valid_entries, key=_score_entry)
            self._walk_dir_idx = candidate_idx
            if used_deadend_reverse:
                old_h = self._heading_dir
                self._heading_dir = candidate_idx
                if old_h != candidate_idx:
                    self._block_dir(old_h, now + 22.0, clear_dist=7.0)
            else:
                delta = (candidate_idx - self._heading_dir) % 8
                if delta in (1, 2):
                    self._turn_sign = 1
                elif delta in (6, 7):
                    self._turn_sign = -1
            self._begin_walk_track(frame, wx, wy, now, travel=(self._migrate_steps_left > 0))
            self._pending_walk_slot = None
            self._pending_attack_slot = None
            self._pending_attack_clicks = 0
            self._pending_attack_hp = None
            self._last_action_was_mob_click = False
            self._approach_arrived_at = -1e9
            self._approach_mob_attempts = 0
            self._approach_mob_best_dist = None
            self._approach_mob_slot = None
            if status_prefix:
                self._walk_status = status_prefix
            elif self._consecutive_failed_walks == 0:
                self._walk_status = "Clicando no chão p/ andar..."
            reason_lbl = status_prefix or f"Andando no chão (dir {candidate_idx + 1}/8)"
            return Action("click", wx, wy, reason=reason_lbl, alert=alert)

        def _get_in_range_pool() -> list[Enemy]:
            return [
                e
                for e in frame.enemies
                if e.dist_tiles <= max_range
                and not _overlaps_player(e.x, e.y, 0.55)
                and (
                    e.dist_tiles <= 1.75
                    or (
                        not e.line_blocked
                        and getattr(e, "approach_xy", None) is None
                        and not _is_point_behind_wall(e.x, e.y)
                    )
                )
                and is_safe_game_point(e.x, e.y, frame.width, frame.height, frame.tile_px, for_walk=False)
                and self._slot(e.x, e.y, frame) not in self._blacklist
            ]

        def _safe_approach_point(ex: int, ey: int) -> tuple[int, int] | None:
            stair_rad = frame.tile_px * 0.72
            if is_safe_game_point(ex, ey, frame.width, frame.height, frame.tile_px, for_walk=True):
                if frame.stair_points and any(
                    hypot(ex - sx, ey - sy) < stair_rad for sx, sy in frame.stair_points
                ):
                    return None
                return ex, ey
            cx, cy = frame.width / 2.0, frame.height / 2.0
            dx, dy = ex - cx, ey - cy
            t = 1.0
            x_min, y_min, x_max, y_max = SAFE_WALK_BOUNDS
            lo_x, hi_x = frame.width * (x_min + 0.005), frame.width * (x_max - 0.005)
            lo_y, hi_y = frame.height * (y_min + 0.005), frame.height * (y_max - 0.005)
            if dx < 0 and ex < lo_x:
                t = min(t, (lo_x - cx) / dx)
            elif dx > 0 and ex > hi_x:
                t = min(t, (hi_x - cx) / dx)
            if dy < 0 and ey < lo_y:
                t = min(t, (lo_y - cy) / dy)
            elif dy > 0 and ey > hi_y:
                t = min(t, (hi_y - cy) / dy)
            ax, ay = int(cx + dx * t), int(cy + dy * t)
            if not is_safe_game_point(ax, ay, frame.width, frame.height, frame.tile_px, for_walk=True):
                return None
            if frame.stair_points and any(
                hypot(ax - sx, ay - sy) < stair_rad for sx, sy in frame.stair_points
            ):
                return None
            return ax, ay

        def _pick_distant_mob(exclude_slot: tuple[int, int] | None = None) -> tuple[Enemy, int, int] | None:
            distant: list[tuple[Enemy, int, int]] = []
            for e in frame.enemies:
                slot = self._slot(e.x, e.y, frame)
                in_attack = e.dist_tiles <= max_range and is_safe_game_point(
                    e.x, e.y, frame.width, frame.height, frame.tile_px, for_walk=False
                )
                detour_xy = getattr(e, "approach_xy", None)
                if (
                    in_attack
                    or e.dist_tiles > 8.5
                    or slot == exclude_slot
                    or slot in self._blacklist
                    or _overlaps_player(e.x, e.y, 0.55)
                    or (detour_xy is None and (e.line_blocked or _is_point_behind_wall(e.x, e.y)))
                ):
                    continue
                if detour_xy is not None:
                    pt = _safe_approach_point(detour_xy[0], detour_xy[1])
                else:
                    pt = _safe_approach_point(e.x, e.y)
                if pt is not None:
                    distant.append((e, pt[0], pt[1]))
            if not distant:
                return None
            hx_raw, hy_raw = _WALK_DIRS[self._heading_dir]
            hlen = hypot(hx_raw, hy_raw) or 1.0
            hx, hy = hx_raw / hlen, hy_raw / hlen
            cx, cy = frame.width / 2.0, frame.height / 2.0

            def _dist_key(item: tuple[Enemy, int, int]) -> float:
                e = item[0]
                vx, vy = e.x - cx, e.y - cy
                vlen = hypot(vx, vy) or 1.0
                fdot = (vx * hx + vy * hy) / vlen
                p_steps = getattr(e, "path_steps", None)
                base_dist = float(p_steps) if p_steps is not None else e.dist_tiles
                return base_dist - 0.15 * fdot

            distant.sort(key=_dist_key)
            return distant[0]

        def _start_unreachable_escape(
            mx: float, my: float, mob_slot: tuple[int, int] | None = None
        ) -> Action | None:
            if mob_slot is not None:
                self._blacklist_slot(mob_slot, now + 25.0)
            self._ignore_far_target_until = max(self._ignore_far_target_until, now + 15.0)
            self._had_target = False
            self._approach_start = None
            self._target_reached_melee = False
            self._approach_sig = None
            self._approach_best_dist = None
            self._approach_mob_attempts = 0
            self._approach_mob_best_dist = None
            self._approach_mob_slot = None
            self._finish_walk_track()
            self._pending_walk_slot = None
            self._pending_attack_slot = None
            self._pending_attack_clicks = 0
            self._pending_attack_hp = None
            self._pending_attack_xy = None
            self._slot_click_counts.clear()
            self._last_mob_click_slot = None
            self._last_mob_click_xy = None
            self._last_mob_click_sig = None
            self._last_mob_click_dist = 0.0
            self._last_action_was_mob_click = False
            self._approach_arrived_at = -1e9
            self._approach_last_tbox_xy = None
            self._approach_target_moving = False
            self._consecutive_failed_walks = 0
            if not self.config.idle_patrol or self.config.nav_mode == "spot":
                return None
            mob_dir = self._nearest_dir(mx - frame.width / 2.0, my - frame.height / 2.0)
            self._heading_dir = (mob_dir + 4) % 8
            self._blocked_dirs.clear()
            for d_off in (-1, 0, 1):
                self._block_dir((mob_dir + d_off) % 8, now + 20.0, clear_dist=8.0)
            steps = max(1, self.config.unreachable_escape_steps)
            if self._migrate_steps_left < steps:
                self._migrate_steps_left = steps
            if not self._pk_fleeing:
                self._unreachable_fleeing = True
                self._unreachable_escape_start = now
            return _emit_safe_walk(
                f"Mob fora de alcance -> saindo ({self._migrate_steps_left} passos)"
            )

        def _approach_distant_mob(pick: tuple[Enemy, int, int]) -> Action:
            cand, ax, ay = pick
            slot = self._slot(cand.x, cand.y, frame)
            moved = _mob_evaded_click(cand)
            actively_chasing = (not camera_still) or (frame.walk_box is not None)
            if _is_same_chased_mob(cand):
                if (
                    actively_chasing
                    and not (moved and frame.walk_box is None)
                    and (now - self._last_mob_click_time) < max(1.6, self.config.same_mob_retry_sec)
                ):
                    return Action("none", reason="Aguardando auto-chase do alvo...")
                retry_wait = (
                    min(0.34, self.config.same_mob_retry_sec)
                    if (moved and frame.walk_box is None)
                    else self.config.same_mob_retry_sec
                )
                if (now - self._last_mob_click_time) < retry_wait:
                    return Action("none", reason="Aguardando confirmação do alvo...")
            same_mob = (
                self._approach_mob_slot is not None
                and abs(slot[0] - self._approach_mob_slot[0]) <= 1
                and abs(slot[1] - self._approach_mob_slot[1]) <= 1
            )
            self._approach_mob_slot = slot
            if not same_mob or self._approach_mob_attempts == 0 or self._approach_mob_best_dist is None:
                self._approach_mob_best_dist = cand.dist_tiles
                self._approach_mob_start = now
                self._approach_mob_attempts = 1
            elif cand.dist_tiles < self._approach_mob_best_dist - 0.35:
                self._approach_mob_best_dist = cand.dist_tiles
                self._approach_mob_start = now
                self._approach_mob_attempts = 1
            else:
                self._approach_mob_attempts += 1
                max_att = 5 if moved else 3
                max_sec = 5.5 if moved else 3.0
                if self._approach_mob_attempts >= max_att or (now - self._approach_mob_start) >= max_sec:
                    self._blacklist_slot(slot, now + 25.0)
                    self._approach_mob_attempts = 0
                    self._approach_mob_best_dist = None
                    self._approach_mob_slot = None
                    other_pick = _pick_distant_mob()
                    if other_pick is not None:
                        return _approach_distant_mob(other_pick)
                    esc_act = _start_unreachable_escape(cand.x, cand.y, slot)
                    if esc_act is not None:
                        return esc_act
                    return Action("none", reason="Mob fora de alcance (ignorado)")
            detour_xy = getattr(cand, "approach_xy", None)
            if detour_xy is None:
                lead_x, lead_y = _aim_point(cand, for_walk=True)
                if (lead_x, lead_y) != (cand.x, cand.y):
                    lead_pt = _safe_approach_point(lead_x, lead_y)
                    if lead_pt is not None:
                        ax, ay = lead_pt
            self._walk_dir_idx = self._nearest_dir(
                ax - frame.width / 2.0, ay - frame.height / 2.0
            )
            self._begin_walk_track(frame, ax, ay, now)
            self._pending_walk_slot = slot
            self._last_mob_click_slot = slot
            self._last_mob_click_xy = (float(ax), float(ay))
            self._last_mob_click_sig = frame.terrain_sig
            self._last_mob_click_time = now
            self._last_mob_click_dist = cand.dist_tiles
            self._last_action_was_mob_click = True
            self._approach_arrived_at = -1e9
            self._last_combat = now
            if detour_xy is not None:
                p_steps = getattr(cand, "path_steps", None)
                lbl = f"Contornando obstáculo até mob ({p_steps if p_steps is not None else cand.dist_tiles:.0f}p)"
                self._walk_status = "Contornando obstáculo..."
                return Action("click", ax, ay, reason=lbl)
            self._walk_status = "Indo até inimigo..."
            return Action("click", ax, ay, reason=f"Indo até mob ({cand.dist_tiles:.1f}t)")

        def _reachable_blockers() -> list[Enemy]:
            return sorted(
                (
                    e
                    for e in frame.enemies
                    if (_is_cardinal_melee(e) if self.config.mode == "melee" else e.dist_tiles <= 1.75)
                    and not _overlaps_player(e.x, e.y, 0.55)
                    and is_safe_game_point(e.x, e.y, frame.width, frame.height, frame.tile_px, for_walk=False)
                    and self._slot(e.x, e.y, frame) not in self._blacklist
                ),
                key=lambda e: (e.hp_pct, e.dist_tiles),
            )

        def _enter_breakout() -> Action:
            self._breakout = True
            self._breakout_start = now
            self._breakout_last_progress = now
            self._breakout_last_hp = frame.target_hp_pct
            self._breakout_steps = max(1, self._migrate_steps_left)
            self._migrate_steps_left = 0
            self._consecutive_failed_walks = 0
            self._ptrain_engaging = False
            self._ptrain_pack_since = None
            self._ptrain_clear_since = None
            self._blocked_dirs.clear()
            self._clear_walk_state()
            return Action("none", reason="Preso entre mobs -> matando p/ sair")

        def _abort_stuck_migration(reason: str) -> Action:
            self._migrate_steps_left = 0
            self._player_evading = False
            self._unreachable_fleeing = False
            self._pk_fleeing = False
            self._pk_breakout = False
            self._breakout = False
            self._cannot_leave_until = now + 25.0
            self._blocked_dirs.clear()
            self._consecutive_failed_walks = 0
            self._last_combat = now
            self._walk_status = reason
            return Action("none", reason=reason)

        def _pk_flee_expired() -> bool:
            if not self._pk_fleeing or frame.danger_pk:
                return False
            since_pk = now - self._pk_last_seen
            if since_pk >= 12.0:
                return True
            if since_pk >= 5.0:
                stalled = (
                    (now - self._pk_flee_start) >= 8.0
                    and hypot(
                        self._odom_x - self._pk_flee_start_odom[0],
                        self._odom_y - self._pk_flee_start_odom[1],
                    )
                    < 1.5
                )
                if self._consecutive_failed_walks >= 2 or stalled:
                    return True
            return False

        def _release_expired_pk_flee() -> None:
            self._pk_fleeing = False
            self._pk_breakout = False
            self._migrate_steps_left = 0
            self._blocked_dirs.clear()
            self._clear_walk_state()
            self._last_combat = now

        def _migration_stalled() -> bool:
            return (
                self._migration_start_ts > 0
                and (now - self._migration_start_ts) >= 20.0
                and hypot(
                    self._odom_x - self._migration_start_odom[0],
                    self._odom_y - self._migration_start_odom[1],
                )
                < 2.2
            )

        def _mig_label(phase: str) -> str:
            pk_alert = self._pk_fleeing
            esc_flee = self._unreachable_fleeing and not pk_alert
            if pk_alert:
                return "PK detectado! Afastando..."
            if self._player_evading:
                if phase == "detour":
                    return f"Player no spot -> desviando ({self._migrate_steps_left} passos)"
                if phase == "start":
                    return f"Player clicado -> mudando de spot ({self._migrate_steps_left} passos)"
                if phase == "wait":
                    return f"Mudando de spot ({self._migrate_steps_left} passos)..."
                return f"Mudando de spot ({self._migrate_steps_left} passos)"
            if esc_flee:
                if phase == "detour":
                    return f"Mob fora de alcance -> desviando ({self._migrate_steps_left} passos)"
                if phase == "wait":
                    return f"Mob fora de alcance -> saindo ({self._migrate_steps_left} passos)..."
                return f"Mob fora de alcance -> saindo ({self._migrate_steps_left} passos)"
            if phase == "detour":
                return f"Migrando (desviando, {self._migrate_steps_left} passos)"
            if phase == "start":
                return f"Exhaust detectado -> migrando ({self._migrate_steps_left} passos)"
            if phase == "wait":
                return f"Migrando ({self._migrate_steps_left} passos)..."
            return f"Migrando de sala ({self._migrate_steps_left} passos)"

        # 1) Gatilho imediato pela mensagem vermelha "This monster is exhausted..." no chat
        #    (ignorado enquanto mata os mobs que prendem ou ja esta migrando/fugindo de PK)
        if (
            frame.is_exhausted_msg
            and not self._breakout
            and self._migrate_steps_left <= 0
            and not self._pk_fleeing
            and (now - self._last_exhaust_migrate) >= 20.0
        ):
            self._last_exhaust_migrate = now
            self._exhaust_migrations += 1
            self._migrate_steps_left = max(1, self.config.migrate_steps)
            self._migration_start_ts = now
            self._migration_start_odom = (self._odom_x, self._odom_y)
            self._breakout_exhausted = False
            self._player_evading = False
            self._unreachable_fleeing = False
            self._had_target = False

        if self.config.mode == "melee" and frame.target_box is not None:
            t_cx = (frame.target_box[0] + frame.target_box[2]) / 2.0
            t_cy = (frame.target_box[1] + frame.target_box[3]) / 2.0
            diag_out = (
                abs(t_cx - frame.width / 2.0) >= frame.tile_px * 0.62
                and abs(t_cy - frame.height / 2.0) >= frame.tile_px * 0.62
            )
            in_attack_reach = (frame.target_dist is None or frame.target_dist <= 1.75) and not diag_out
        else:
            in_attack_reach = (
                frame.target_dist is None
                or frame.target_dist <= (1.75 if self.config.mode == "melee" else max_range)
            )
        # Jogo mantem o alvo inalcancavel selecionado: ignora a caixa vermelha p/ seguir andando/atacando outros
        ignore_far_target = frame.has_target and not in_attack_reach and now < self._ignore_far_target_until

        walk_done_status = ""
        walk_just_arrived = False
        walk_arrived_travel = False

        target_enemy = _match_target_enemy() if (frame.has_target and not ignore_far_target) else None
        if frame.has_target and not ignore_far_target:
            if (
                self.config.strong_sword
                and not self.effective_farm_mode
                and not self.ptrain_active
                and in_attack_reach
                and self._had_target
                and (now - self._target_start) >= self.config.strong_sword_sec
            ):
                if not self._strong_kill_active:
                    self._strong_kill_active = True
                    self._strong_kill_progress = now
        else:
            # Limpa estado de kill forte assim que o alvo sumiu
            hold_sec = 0.75 if self._strong_kill_active else 0.0
            if not self._had_target or (now - self._last_target_seen) >= hold_sec:
                self._strong_kill_active = False

        ptrain_adj_in: list[Enemy] = []
        ptrain_adj_hold: list[Enemy] = []
        if self.ptrain_active and not self._breakout:
            ptrain_adj_in = [e for e in frame.enemies if e.dist_tiles <= 1.85 and not e.line_blocked]
            ptrain_adj_hold = [e for e in frame.enemies if e.dist_tiles <= 2.05 and not e.line_blocked]
            if not self._ptrain_engaging:
                if len(ptrain_adj_in) >= max(1, self.config.ptrain_min_mobs):
                    if self._ptrain_pack_since is None:
                        self._ptrain_pack_since = now
                    if (now - self._ptrain_pack_since) >= 0.25:
                        self._ptrain_engaging = True
                        self._ptrain_clear_since = None
                        self._clear_walk_state()
                        self._last_combat = now
                else:
                    self._ptrain_pack_since = None
            else:
                self._ptrain_pack_since = None
                if len(ptrain_adj_hold) == 0:
                    if self._ptrain_clear_since is None:
                        self._ptrain_clear_since = now
                    if (now - self._ptrain_clear_since) >= 0.50:
                        self._ptrain_engaging = False
                        self._ptrain_clear_since = None
                        self._just_killed_at = now
                        self._post_kill_loot_until = now + 1.15
                        self._last_combat = now
                else:
                    self._ptrain_clear_since = None
                    self._last_combat = now

        def _sync_skill2(want_on: bool, reason_on: str, reason_off: str) -> Action | None:
            if want_on == self._skill2_on:
                return None
            if (now - self._skill2_toggle_at) < 0.55:
                return None
            self._skill2_on = want_on
            self._skill2_toggle_at = now
            self._last_skill = now
            return Action("key", scancode=SC_Q, reason=reason_on if want_on else reason_off)

        want_skill2 = bool(
            (
                self.ptrain_active
                and self._ptrain_engaging
                and len(ptrain_adj_hold) > 0
                and not self._breakout
                and not self._pk_fleeing
                and self._migrate_steps_left <= 0
            )
            or (now < self._unstick_skill2_until)
        )

        # Durante patrulha/aproximacao normal (nao migracao/fuga): mob em alcance de ataque interrompe a caminhada imediatamente
        # (mas se acabamos de clicar nesse mesmo mob na aproximacao, espera a caixa vermelha aparecer antes de re-clicar!)
        if (
            self._pending_walk_sig is not None
            and not self._walk_is_travel
            and self._migrate_steps_left <= 0
            and not self._pk_fleeing
        ):
            if self._swap_step:
                self._clear_walk_state()
            elif self._pending_walk_slot is not None and frame.has_target and not ignore_far_target:
                self._clear_walk_state()
            elif not frame.has_target and (now - self._last_click) >= 0.08 and not self.ptrain_active:
                in_pool = _get_in_range_pool()
                actively_chasing = (not camera_still) or (frame.walk_box is not None)
                should_interrupt_for_pool = False
                if in_pool:
                    for e_in in in_pool:
                        same_chased = self._pending_walk_slot is not None and _is_same_chased_mob(e_in)
                        if not same_chased:
                            should_interrupt_for_pool = True
                            break
                        if (
                            e_in.dist_tiles <= 1.65
                            and self._last_mob_click_dist > 2.5
                            and any(e2 is not e_in and e2.dist_tiles > 2.0 for e2 in frame.enemies)
                        ):
                            should_interrupt_for_pool = True
                            break
                        if (
                            frame.walk_box is None
                            and camera_still
                            and _mob_evaded_click(e_in)
                            and (now - self._last_mob_click_time) >= 0.34
                        ):
                            should_interrupt_for_pool = True
                            break
                        if not actively_chasing and (now - self._last_mob_click_time) >= self.config.same_mob_retry_sec:
                            should_interrupt_for_pool = True
                            break
                if should_interrupt_for_pool:
                    self._clear_walk_state()
                    walk_just_arrived = True
                elif self._pending_walk_slot is None and _pick_distant_mob() is not None:
                    # Patrulha livre no chao avistou mob alcancavel na tela: interrompe caminhada e clica no mob na hora!
                    self._clear_walk_state()
                    walk_just_arrived = True
                    walk_done_status = "Inimigo avistado -> indo até mob"
                elif (
                    self._pending_walk_slot is not None
                    and frame.walk_box is None
                    and self._last_mob_click_xy is not None
                    and (now - self._last_mob_click_time) >= 0.34
                    and frame.enemies
                    and all(_mob_evaded_click(e) for e in frame.enemies)
                    and _pick_distant_mob() is not None
                ):
                    # Mob desviou do raio da caminhada (clique caiu no chao vazio): re-mira sem esperar 3s
                    self._clear_walk_state()
                    walk_just_arrived = True

        # 1a) Trava universal de caminhada: espera a caminhada clicada terminar antes de qualquer outra acao
        walk_state = self._check_walk_state(frame, now)
        if walk_state == "walking":
            if self._walk_is_travel and self._migrate_steps_left > 0:
                return Action("none", reason=_mig_label("wait"), alert=self._pk_fleeing)
            if self._pending_walk_slot is not None:
                return Action("none", reason="Indo até mob — aguardando caminhada...")
            return Action("none", reason="Aguardando fim da caminhada...")
        if walk_state == "arrived":
            was_travel = self._walk_is_travel
            was_approach = self._pending_walk_slot is not None
            score = self._walk_peak_motion
            self._finish_walk_track()
            self._heading_dir = self._walk_dir_idx
            self._record_walk_advance(now)
            self._prune_blacklist(now)
            self._consecutive_failed_walks = 0
            self._breakout_exhausted = False
            self._pending_walk_slot = None
            walk_just_arrived = True
            walk_arrived_travel = was_travel
            if was_travel and self._migrate_steps_left > 0:
                self._migrate_steps_left -= 1
                if self._unreachable_fleeing and not self._pk_fleeing and _get_in_range_pool():
                    self._migrate_steps_left = 0
                    self._unreachable_fleeing = False
                elif self._migrate_steps_left <= 0:
                    if self._unreachable_fleeing and not self._pk_fleeing:
                        self._ignore_far_target_until = max(self._ignore_far_target_until, now + 8.0)
                    self._pk_fleeing = False
                    self._pk_breakout = False
                    self._unreachable_fleeing = False
                    self._player_evading = False
                    self._breakout_exhausted = False
                    self._walk_status = "Novo spot alcançado!"
                    self._last_combat = now
                    return Action("none", reason=self._walk_status)
            elif was_approach:
                walk_done_status = "Indo até inimigo..."
                self._walk_status = walk_done_status
                self._approach_arrived_at = now
            else:
                walk_done_status = f"Andando OK ({score:.1f})"
                self._walk_status = walk_done_status
                if self.config.nav_mode == "circuit":
                    self._circuit_counter += 1
                    if self._circuit_counter >= max(2, self.config.circuit_steps):
                        self._circuit_counter = 0
                        self._heading_dir = (self._heading_dir + 4) % 8
                        self._blocked_dirs.clear()
                        self._visited_pts = [(self._odom_x, self._odom_y)]
                        walk_done_status = f"Circuito: invertendo sentido (dir {self._heading_dir + 1}/8)"
                        self._walk_status = walk_done_status
        elif walk_state == "blocked":
            was_travel = self._walk_is_travel
            failed_slot = self._pending_walk_slot
            self._finish_walk_track()
            self._pending_walk_slot = None
            if was_travel and self._migrate_steps_left > 0:
                pk_alert = self._pk_fleeing
                esc_flee = self._unreachable_fleeing and not pk_alert
                if esc_flee and (_get_in_range_pool() or (now - self._unreachable_escape_start) >= 12.0):
                    self._migrate_steps_left = 0
                    self._unreachable_fleeing = False
                    if _get_in_range_pool():
                        walk_just_arrived = True
                    else:
                        self._ignore_far_target_until = max(self._ignore_far_target_until, now + 8.0)
                else:
                    self._consecutive_failed_walks += 1
                    self._block_dir(self._walk_dir_idx, now + 18.0)
                    if pk_alert and _pk_flee_expired():
                        _release_expired_pk_flee()
                        walk_just_arrived = True
                    else:
                        blockers = _reachable_blockers()
                        fail_thresh = 2 if (self._player_evading or len(blockers) >= 3) else 4
                        if (
                            not self._breakout_exhausted
                            and self._consecutive_failed_walks >= (4 if pk_alert else fail_thresh)
                            and blockers
                        ):
                            if pk_alert:
                                self._pk_fleeing = False
                                self._pk_breakout = True
                            return _enter_breakout()
                        if not pk_alert and (
                            (self._consecutive_failed_walks >= 6 and (not blockers or self._breakout_exhausted))
                            or _migration_stalled()
                        ):
                            return _abort_stuck_migration("Sem saída do local -> mantendo treino (player ignorado)")
                        if self._consecutive_failed_walks >= 8:
                            self._blocked_dirs.clear()
                            self._consecutive_failed_walks = 0
                        w_act = _emit_safe_walk(_mig_label("detour"), alert=pk_alert)
                        if w_act.kind == "none":
                            if pk_alert:
                                if blockers and not self._breakout_exhausted:
                                    self._pk_fleeing = False
                                    self._pk_breakout = True
                                    return _enter_breakout()
                                if not frame.danger_pk and (now - self._pk_last_seen) >= 5.0:
                                    _release_expired_pk_flee()
                                    walk_just_arrived = True
                                else:
                                    return w_act
                            else:
                                if blockers and not self._breakout_exhausted:
                                    return _enter_breakout()
                                return _abort_stuck_migration("Sem saída do local -> mantendo treino (player ignorado)")
                        else:
                            return w_act
            elif failed_slot is not None:
                closing_in = any(
                    _is_same_chased_mob(e) and e.dist_tiles < self._last_mob_click_dist - 0.25
                    for e in frame.enemies
                )
                if self._migrate_steps_left > 0:
                    self._blacklist_slot(failed_slot, now + 25.0)
                elif _get_in_range_pool() or closing_in:
                    # Mob melee bloqueou a passagem ou o proprio alvo ja esta vindo na direcao do player
                    walk_just_arrived = True
                    self._approach_arrived_at = now
                else:
                    self._blacklist_slot(failed_slot, now + 25.0)
                    if _pick_distant_mob() is not None:
                        walk_just_arrived = True
                        walk_done_status = "Alvo bloqueado -> trocando p/ outro inimigo"
                    else:
                        mx = frame.width / 2.0 + failed_slot[0] * frame.tile_px
                        my = frame.height / 2.0 + failed_slot[1] * frame.tile_px
                        esc_act = _start_unreachable_escape(mx, my, failed_slot)
                        if esc_act is not None:
                            return esc_act
                        return Action("none", reason="Mob fora de alcance (ignorado)")
            else:
                self._consecutive_failed_walks += 1
                self._block_dir(self._walk_dir_idx, now + 18.0)
                if self._consecutive_failed_walks >= 8:
                    self._blocked_dirs.clear()
                    self._consecutive_failed_walks = 0
                rot_status = "Parede -> desviando p/ frente/lado"
                self._walk_status = rot_status
                walk_just_arrived = True
                if self._migrate_steps_left <= 0:
                    walk_done_status = rot_status

        if self.effective_farm_mode:
            want_strong = True
        elif self.ptrain_active:
            want_strong = bool(self._breakout and self.config.strong_sword)
        else:
            want_strong = bool(
                (self.config.strong_sword and self._strong_kill_active)
                or (self._breakout and self.config.strong_sword)
            )

        # 1b) Controle fechado de troca de espada (sincronizado pelo icone do HUD + popup roxo)
        if not self._pk_fleeing:
            swap_act = self._step_weapon_swap(frame, now, want_strong=want_strong)
            if swap_act is not None:
                return swap_act

        # Skill 2 e toggle: se nao for para usar agora e estiver ativa, desativa imediatamente
        if not want_skill2 and self._skill2_on:
            off_act = _sync_skill2(False, "", "Desativando Skill 2")
            if off_act is not None:
                return off_act

        # 1c) Preso: mata os mobs colados (com a espada amarela, se ligada) e depois retoma a migracao
        if self._breakout:
            hitting_blocker = (
                frame.has_target
                and not ignore_far_target
                and in_attack_reach
                and (frame.target_dist is None or frame.target_dist <= 1.75)
            )
            if (
                not hitting_blocker
                and self._pending_attack_slot is not None
                and self._pending_attack_clicks >= _max_uninteractable_clicks(self._pending_attack_slot)
                and (now - self._last_mob_click_time) >= self.config.same_mob_retry_sec
            ):
                self._blacklist_slot(self._pending_attack_slot, now + 25.0)
                self._pending_attack_slot = None
                self._pending_attack_clicks = 0
            adjacent = _reachable_blockers()
            if hitting_blocker:
                self._last_target_seen = now
                self._pending_attack_slot = None
                self._pending_attack_clicks = 0
                if frame.target_hp_pct is not None and (
                    self._breakout_last_hp is None or frame.target_hp_pct < self._breakout_last_hp - 0.01
                ):
                    self._breakout_last_hp = frame.target_hp_pct
                    self._breakout_last_progress = now
            elif self._breakout_last_hp is not None:
                self._breakout_last_hp = None
                self._breakout_last_progress = now
            # Sem mob colado alcancavel -> retoma a migracao
            if not hitting_blocker and not adjacent:
                self._breakout = False
                if self._pk_breakout:
                    self._pk_fleeing = bool(frame.danger_pk or (now - self._pk_last_seen) < 6.0)
                    self._pk_breakout = False
                self._migrate_steps_left = max(1, self._breakout_steps)
                self._migration_start_ts = now
                self._migration_start_odom = (self._odom_x, self._odom_y)
                self._blocked_dirs.clear()
                self._had_target = False
                self._last_exhaust_migrate = now
                return Action("none", reason="Caminho livre -> retomando migração")
            # Sem dano por 15s (ou teto 2 min) -> desiste de sair p/ nao travar em loop
            if (now - self._breakout_last_progress) >= 15.0 or (now - self._breakout_start) > 120.0:
                self._breakout_exhausted = True
                return _abort_stuck_migration("Sem dano p/ abrir caminho -> mantendo spot")
            if self.config.strong_sword and not self._sword_strong:
                swap_bo = self._step_weapon_swap(frame, now, want_strong=True)
                if swap_bo is not None:
                    return swap_bo
            if adjacent and not hitting_blocker and (now - self._last_click) >= self.config.click_cooldown:
                slot = self._slot(adjacent[0].x, adjacent[0].y, frame)
                if (
                    self._same_mob_slot(slot, self._last_mob_click_slot)
                    and (now - self._last_mob_click_time) < self.config.same_mob_retry_sec
                ):
                    return Action("none", reason="Preso: aguardando confirmação do alvo...")
                if slot == self._pending_attack_slot:
                    self._pending_attack_clicks += 1
                else:
                    self._pending_attack_slot = slot
                    self._pending_attack_clicks = 1
                self._last_click = now
                self._last_mob_click_slot = slot
                self._last_mob_click_time = now
                self._last_action_was_mob_click = True
                return Action("click", adjacent[0].x, adjacent[0].y, reason=f"Preso: atacando mob ({len(adjacent)} colados)")
            return Action("none", reason=f"Preso: matando mobs p/ sair ({len(adjacent)} colados)")

        # 2) Trava de acao (Migracao de Sala / Fuga de Mob Fora de Alcance / PK):
        #    so libera ataque/outras acoes quando todos os passos verificados terminarem
        if self._migrate_steps_left > 0:
            pk_alert = self._pk_fleeing
            esc_flee = self._unreachable_fleeing and not pk_alert
            if esc_flee and (_get_in_range_pool() or (now - self._unreachable_escape_start) >= 12.0):
                self._migrate_steps_left = 0
                self._unreachable_fleeing = False
                if not _get_in_range_pool():
                    self._ignore_far_target_until = max(self._ignore_far_target_until, now + 8.0)
            elif pk_alert and _pk_flee_expired():
                _release_expired_pk_flee()
            else:
                if not pk_alert and _migration_stalled():
                    return _abort_stuck_migration("Sem saída do local -> mantendo treino (player ignorado)")
                if walk_just_arrived or (now - self._last_click) >= self.config.click_cooldown:
                    phase = "step" if walk_arrived_travel else "start"
                    w_act = _emit_safe_walk(_mig_label(phase), alert=pk_alert)
                    if w_act.kind == "none":
                        blockers = _reachable_blockers()
                        if blockers and not self._breakout_exhausted:
                            if pk_alert:
                                self._pk_fleeing = False
                                self._pk_breakout = True
                            return _enter_breakout()
                        if not pk_alert:
                            return _abort_stuck_migration("Sem saída do local -> mantendo treino (player ignorado)")
                    return w_act
                return Action("none", reason=_mig_label("wait"), alert=pk_alert)

        if self.ptrain_active:
            if (
                not self._ptrain_engaging
                and not self._breakout_exhausted
                and self._consecutive_failed_walks >= 3
                and _reachable_blockers()
            ):
                return _enter_breakout()
            if self._ptrain_engaging:
                self._had_target = False
                self._pending_attack_slot = None
                self._pending_attack_clicks = 0
                if len(ptrain_adj_hold) > 0:
                    self._last_combat = now
                    on_act = _sync_skill2(
                        True, f"pTrain: ativando Skill 2 ({len(ptrain_adj_hold)} mobs)", ""
                    )
                    if on_act is not None:
                        return on_act
                    loot_act = self._try_loot_hand(frame, now)
                    if loot_act is not None:
                        return loot_act
                    return Action("none", reason=f"pTrain: Skill 2 ativa ({len(ptrain_adj_hold)} mobs)")
                return Action("none", reason="pTrain: confirmando fim do pack...")
            if self._ptrain_pack_since is not None:
                return Action("none", reason=f"pTrain: confirmando {len(ptrain_adj_in)} mobs...")
            if now < self._post_kill_loot_until and frame.loot_button is not None:
                pk_loot = self._try_loot_hand(frame, now, post_kill=True)
                if pk_loot is not None:
                    return pk_loot
            if self.config.nav_mode == "spot":
                return Action("none", reason=f"pTrain (Spot): aguardando mobs ({len(ptrain_adj_in)}/{self.config.ptrain_min_mobs})")
            if not walk_just_arrived and (now - self._last_click) < self.config.click_cooldown:
                return Action("none", reason="pTrain: aguardando pós-clique")
            w_prefix = f"pTrain: lurando ({len(ptrain_adj_in)}/{self.config.ptrain_min_mobs} mobs)"
            w_act = _emit_safe_walk(w_prefix)
            if w_act.kind == "none" and self._blocked_dirs:
                self._blocked_dirs.clear()
                w_act = _emit_safe_walk(w_prefix)
            if w_act.kind == "none" and not self._breakout_exhausted and _reachable_blockers():
                return _enter_breakout()
            return w_act

        if frame.has_target and not ignore_far_target:
            self._target_lost_frames = 0
            self._last_target_seen = now
            self._pending_attack_slot = None
            self._pending_attack_clicks = 0
            self._pending_attack_hp = None
            self._pending_attack_xy = None
            self._slot_click_counts.clear()
            self._last_mob_click_slot = None
            self._last_mob_click_xy = None
            self._last_mob_click_sig = None
            self._last_mob_click_dist = 0.0
            self._last_action_was_mob_click = False
            self._approach_arrived_at = -1e9
            if in_attack_reach:
                self._clear_walk_state()
                self._target_reached_melee = True
                self._approach_start = None
                self._approach_sig = None
                self._approach_best_dist = None
                self._approach_last_tbox_xy = None
                self._approach_target_moving = False
                self._approach_mob_attempts = 0
                self._approach_mob_best_dist = None
                self._approach_mob_slot = None

            if not self._had_target:
                self._start_target(now, frame.target_hp_pct)
                if in_attack_reach:
                    self._target_reached_melee = True
                else:
                    self._approach_start = now
                    self._approach_sig = frame.terrain_sig
                    self._last_approach_move = now
                    self._approach_best_dist = frame.target_dist
                    self._last_dist_progress = now
            else:
                self._last_combat = now
                self._current_age = now - self._target_start
                if frame.target_hp_pct is not None and (
                    self._last_hp is None or frame.target_hp_pct < self._last_hp - 0.01
                ):
                    self._last_hp = frame.target_hp_pct
                    self._last_progress = now
                    self._strong_kill_progress = now

            if frame.target_box is not None:
                tbx = (frame.target_box[0] + frame.target_box[2]) / 2.0
                tby = (frame.target_box[1] + frame.target_box[3]) / 2.0
                target_slot: tuple[int, int] | None = self._slot(tbx, tby, frame)
                self._last_target_xy = (tbx, tby)
            else:
                tbx = tby = 0.0
                target_slot = None
            self._last_target_slot = target_slot

            if not in_attack_reach:
                # Se perseguindo alvo distante (> 2.5t) e outro mob encostar em melee (<= 1.65t), troca na hora
                if (
                    self.config.mode == "melee"
                    and frame.target_dist is not None
                    and frame.target_dist > 2.5
                    and (now - self._last_click) >= self.config.click_cooldown
                ):
                    interceptors = [
                        e
                        for e in _get_in_range_pool()
                        if e.dist_tiles <= 1.65
                        and (
                            target_slot is None
                            or not self._same_mob_slot(self._slot(e.x, e.y, frame), target_slot)
                        )
                    ]
                    if interceptors:
                        _sort_enemies(interceptors)
                        near_e = interceptors[0]
                        near_slot = self._slot(near_e.x, near_e.y, frame)
                        self._clear_walk_state()
                        self._start_target(now, near_e.hp_pct)
                        self._last_click = now
                        self._last_mob_click_slot = near_slot
                        self._last_mob_click_xy = (float(near_e.x), float(near_e.y))
                        self._last_mob_click_sig = frame.terrain_sig
                        self._last_mob_click_time = now
                        self._last_mob_click_dist = near_e.dist_tiles
                        self._last_action_was_mob_click = True
                        return Action(
                            "click",
                            near_e.x,
                            near_e.y,
                            reason=f"Alvo longe ({frame.target_dist:.1f}t) -> atacando mob colado ({near_e.dist_tiles:.1f}t)",
                        )

                # Se o mob ja estava em combate melee e recuou (ex.: Drow Mage/Sorceress kitando),
                # inicia janela fresca de perseguicao em vez de usar _target_start antigo!
                if self._approach_start is None:
                    self._approach_start = now
                    self._approach_sig = frame.terrain_sig
                    self._last_approach_move = now
                    self._approach_best_dist = frame.target_dist
                    self._last_dist_progress = now
                    self._approach_last_tbox_xy = (tbx, tby) if frame.target_box is not None else None
                    self._approach_target_moving = self._target_reached_melee

                terrain_moved = self._approach_sig is not None and terrain_motion(
                    self._approach_sig, frame.terrain_sig
                ) >= self.config.min_motion_score
                if frame.target_dist is not None and (
                    self._approach_best_dist is None
                    or frame.target_dist < self._approach_best_dist - 0.25
                ):
                    self._approach_best_dist = frame.target_dist
                    self._last_dist_progress = now
                    self._last_approach_move = now
                    self._walk_status = "Aproximando do alvo..."
                elif terrain_moved:
                    self._approach_sig = frame.terrain_sig
                    self._last_approach_move = now
                    self._walk_status = "Aproximando do alvo..."
                    if self._target_reached_melee:
                        self._last_dist_progress = now

                if frame.target_box is not None:
                    if self._approach_last_tbox_xy is None:
                        self._approach_last_tbox_xy = (tbx, tby)
                    elif (
                        hypot(tbx - self._approach_last_tbox_xy[0], tby - self._approach_last_tbox_xy[1])
                        >= frame.tile_px * 0.35
                    ):
                        self._approach_last_tbox_xy = (tbx, tby)
                        if terrain_moved or (now - self._last_approach_move) < 0.8:
                            self._approach_target_moving = True
                            self._last_dist_progress = now

                chase_cap = 8.0 if (self._approach_target_moving or self._target_reached_melee) else 4.5
                # Desiste rapido se parou na parede (1.2s), nao encurtou distancia mesmo com animacao/flecha (2.2s) ou cap
                if (
                    (now - self._last_approach_move) >= 1.2
                    or (now - self._last_dist_progress) >= 2.2
                    or (now - self._approach_start) >= chase_cap
                ):
                    if target_slot is not None:
                        self._blacklist_slot(target_slot, now + 20.0)
                    other = _pick_other(target_slot)
                    if other is not None:
                        self._ignore_far_target_until = now + 12.0
                        self._had_target = False
                        self._approach_sig = None
                        self._approach_best_dist = None
                        self._start_target(now, other.hp_pct)
                        self._last_click = now
                        return Action(
                            "click",
                            other.x,
                            other.y,
                            reason="Alvo bloqueado -> trocando p/ mob próximo",
                        )
                    other_distant = _pick_distant_mob(exclude_slot=target_slot)
                    if other_distant is not None:
                        self._ignore_far_target_until = now + 12.0
                        self._had_target = False
                        self._approach_sig = None
                        self._approach_best_dist = None
                        return _approach_distant_mob(other_distant)
                    if frame.target_box is not None:
                        tx = (frame.target_box[0] + frame.target_box[2]) / 2.0
                        ty = (frame.target_box[1] + frame.target_box[3]) / 2.0
                    else:
                        dx, dy = _WALK_DIRS[self._walk_dir_idx]
                        tx = frame.width / 2.0 + dx * frame.tile_px * 2.0
                        ty = frame.height / 2.0 + dy * frame.tile_px * 2.0
                    esc_act = _start_unreachable_escape(tx, ty, target_slot)
                    if esc_act is not None:
                        return esc_act
                    return Action("none", reason="Alvo fora de alcance (ignorado)")

            # Mob forte que aguentou strong_sword_sec com a espada de treino -> pega a amarela p/ matar
            if (
                self.config.strong_sword
                and not self.effective_farm_mode
                and not self.ptrain_active
                and in_attack_reach
                and not self._sword_strong
                and self._had_target
                and self._current_age >= self.config.strong_sword_sec
            ):
                if not self._strong_kill_active:
                    self._strong_kill_active = True
                    self._strong_kill_progress = now
                swap_7m = self._step_weapon_swap(frame, now, want_strong=True)
                if swap_7m is not None:
                    return swap_7m

            # Seguranca pos-troca: se ja esta com espada forte e o HP do alvo nao cai por 25s, destrava em vez de congelar
            if (
                self._sword_strong
                and self._strong_kill_active
                and frame.target_hp_pct is not None
                and self._strong_kill_progress > 0.0
                and (now - self._strong_kill_progress) >= 25.0
            ):
                if target_slot is not None:
                    self._blacklist_slot(target_slot, now + 20.0)
                self._strong_kill_active = False
                other = _pick_other(target_slot)
                if other is not None:
                    self._start_target(now, other.hp_pct)
                    self._last_click = now
                    return Action("click", other.x, other.y, reason="Alvo sem dano c/ espada forte -> trocando alvo")
                if self.config.idle_patrol and self.config.nav_mode != "spot":
                    self._had_target = False
                    return _emit_safe_walk("Alvo sem dano c/ espada forte -> saindo")

            if (
                in_attack_reach
                and self.config.unstick_10hit != "off"
                and frame.target_hp_pct is not None
                and (now - self._last_progress) >= self.config.no_damage_sec
                and (now - self._last_unstick) >= self.config.no_damage_sec
            ):
                self._last_unstick = now
                self._last_progress = now
                if self.config.unstick_10hit == "skill_q":
                    self._unstick_skill2_until = now + 1.8
                    on_act = _sync_skill2(True, "Regra 10-Hits -> Ativando Skill 2", "")
                    if on_act is not None:
                        return on_act
                if self.config.unstick_10hit == "switch_mob" and not self.config.strong_sword:
                    other = _pick_other(target_slot)
                    if other is not None:
                        if target_slot is not None:
                            self._blacklist_slot(target_slot, now + 15.0)
                        self._start_target(now, other.hp_pct)
                        self._last_click = now
                        return Action(
                            "click",
                            other.x,
                            other.y,
                            reason="Regra 10-Hits -> Trocando mob",
                        )

            # Com espada forte ligada, fica no mob ate os 7 min (sem troca por "travado"/anti-exhaust)
            if (
                self.config.stuck_timeout_sec > 0
                and not self.config.strong_sword
                and frame.target_hp_pct is not None
                and (now - self._last_progress) >= self.config.stuck_timeout_sec
            ):
                if target_slot is not None:
                    self._blacklist_slot(target_slot, now + 15.0)
                other = _pick_other(target_slot)
                if other is not None:
                    self._start_target(now, other.hp_pct)
                    self._last_click = now
                    return Action(
                        "click",
                        other.x,
                        other.y,
                        reason="Sem dano/travado -> trocando alvo",
                    )

            if (
                self.config.anti_exhaust_sec > 0
                and not self.config.strong_sword
                and (now - self._target_start) >= self.config.anti_exhaust_sec
            ):
                if self.config.migrate_on_exhaust:
                    self._last_exhaust_migrate = now
                    self._exhaust_migrations += 1
                    self._migrate_steps_left = max(1, self.config.migrate_steps)
                    self._migration_start_ts = now
                    self._migration_start_odom = (self._odom_x, self._odom_y)
                    self._breakout_exhausted = False
                    self._player_evading = False
                    self._unreachable_fleeing = False
                    self._had_target = False
                    self._finish_walk_track()
                    return _emit_safe_walk(f"Anti-Exhaust -> migrando ({self._migrate_steps_left} passos)")
                other = _pick_other(target_slot)
                if other is not None:
                    if target_slot is not None:
                        self._blacklist_slot(target_slot, now + 25.0)
                    self._start_target(now, other.hp_pct)
                    self._last_click = now
                    return Action(
                        "click",
                        other.x,
                        other.y,
                        reason="Anti-Exhaust -> trocando alvo",
                    )

            if in_attack_reach:
                loot_act = self._try_loot_hand(frame, now)
                if loot_act is not None:
                    return loot_act

            return Action("none", reason=f"Atacando ({int(self._current_age)}s)")

        if self._had_target:
            self._target_lost_frames += 1
            matched_old: Enemy | None = None
            match_radius = frame.tile_px * (2.2 if (not camera_still or frame.walk_box is not None) else 0.95)
            if self._last_target_slot is not None:
                for e in frame.enemies:
                    if (
                        self._slot(e.x, e.y, frame) == self._last_target_slot
                        or (
                            self._last_target_xy is not None
                            and hypot(e.x - self._last_target_xy[0], e.y - self._last_target_xy[1])
                            <= match_radius
                        )
                    ) and (self._last_hp is None or e.hp_pct <= self._last_hp + 0.12):
                        matched_old = e
                        break
            # HP do alvo segue caindo mesmo com caixa vermelha oculta neste frame: mantem ataque travado sem re-clicar!
            if (
                matched_old is not None
                and self._last_hp is not None
                and matched_old.hp_pct < self._last_hp - 0.01
            ):
                self._last_hp = matched_old.hp_pct
                self._last_progress = now
                self._last_target_seen = now
                self._last_combat = now
                self._target_lost_frames = 0
                self._current_age = now - self._target_start
                return Action("none", reason=f"Atacando ({int(self._current_age)}s)")

            old_still_present = matched_old is not None
            old_gone_new_ready = (
                self._last_target_slot is not None
                and not old_still_present
                and (bool(_get_in_range_pool()) or _pick_distant_mob() is not None)
            )
            fast_low_hp_kill = (
                not old_still_present
                and self._last_hp is not None
                and self._last_hp <= 0.70
            )
            if fast_low_hp_kill:
                min_confirm_sec = 0.0
                min_confirm_frames = 1
            elif old_gone_new_ready:
                min_confirm_sec = 0.16
                min_confirm_frames = 2
            elif old_still_present:
                min_confirm_sec = 1.10
                min_confirm_frames = 3
            else:
                min_confirm_sec = 0.28
                min_confirm_frames = 2
            max_hold_sec = 1.15 if old_still_present else 0.72
            if old_still_present and (not camera_still or frame.walk_box is not None):
                min_confirm_sec = max(min_confirm_sec, 1.35)
                max_hold_sec = 1.60
            if (
                self._target_lost_frames < min_confirm_frames
                or (now - self._last_target_seen) < min_confirm_sec
            ) and (now - self._last_target_seen) < max_hold_sec:
                return Action("none", reason="Confirmando morte do alvo...")
            was_melee_target = self._target_reached_melee or (
                self._last_target_slot is not None
                and abs(self._last_target_slot[0]) <= 1
                and abs(self._last_target_slot[1]) <= 1
            )
            if not old_still_present:
                if self._current_age >= 1.2:
                    self._kills += 1
                self._just_killed_at = now
                if was_melee_target:
                    self._post_kill_loot_until = now + 1.15
            self._had_target = False
            self._strong_kill_active = False
            self._target_lost_frames = 0
            self._last_target_slot = None
            self._last_target_xy = None
            self._approach_start = None
            self._target_reached_melee = False
            self._last_mob_click_slot = None
            self._last_mob_click_dist = 0.0
            self._last_action_was_mob_click = False
            self._approach_arrived_at = -1e9
            self._current_age = 0.0
            self._last_hp = None
            self._approach_mob_attempts = 0
            self._approach_mob_best_dist = None
            self._approach_mob_slot = None

        # Se o HP do mob no slot clicado caiu, ele e um inimigo real (nao cenario): zera falhas p/ nunca dar blacklist
        if self._pending_attack_slot is not None and self._pending_attack_hp is not None:
            pending_mob = next(
                (e for e in frame.enemies if self._slot(e.x, e.y, frame) == self._pending_attack_slot),
                None,
            )
            if pending_mob is not None and pending_mob.hp_pct < self._pending_attack_hp - 0.01:
                self._pending_attack_hp = pending_mob.hp_pct
                self._pending_attack_clicks = 0
                self._slot_click_counts.pop(self._pending_attack_slot, None)

        # Se clicou 2x no mesmo slot (4x se acabou de nascer) sem o jogo abrir a caixa vermelha de alvo, e cenario -> sai do local
        if (
            self._pending_attack_slot is not None
            and self._pending_attack_clicks >= _max_uninteractable_clicks(self._pending_attack_slot)
            and (now - self._last_mob_click_time) >= self.config.same_mob_retry_sec
        ):
            failed_slot = self._pending_attack_slot
            self._blacklist_slot(failed_slot, now + 25.0)
            self._slot_click_counts.pop(failed_slot, None)
            self._pending_attack_slot = None
            self._pending_attack_clicks = 0
            self._pending_attack_hp = None
            self._last_mob_click_slot = None
            self._last_action_was_mob_click = False
            self._last_combat = min(self._last_combat, now - self.config.idle_patrol_sec)
            if not _get_in_range_pool() and _pick_distant_mob() is None:
                mx = frame.width / 2.0 + failed_slot[0] * frame.tile_px
                my = frame.height / 2.0 + failed_slot[1] * frame.tile_px
                esc_act = _start_unreachable_escape(mx, my, failed_slot)
                if esc_act is not None:
                    return esc_act

        if now < self._post_kill_loot_until and frame.loot_button is not None:
            pk_loot = self._try_loot_hand(frame, now, post_kill=True)
            if pk_loot is not None:
                return pk_loot

        awaiting_mob_confirm = (
            self._last_action_was_mob_click
            and (now - self._last_mob_click_time) < self.config.same_mob_retry_sec
        ) or ((now - self._approach_arrived_at) < 0.45)

        pool = _get_in_range_pool()
        if pool:
            _sort_enemies(pool)
            cand = pool[0]
            slot = self._slot(cand.x, cand.y, frame)
            moved = _mob_evaded_click(cand)
            actively_chasing = (not camera_still) or (frame.walk_box is not None)
            if _is_same_chased_mob(cand):
                if (
                    actively_chasing
                    and not (moved and frame.walk_box is None)
                    and (now - self._last_mob_click_time) < max(1.6, self.config.same_mob_retry_sec)
                ):
                    return Action("none", reason="Aguardando auto-chase do alvo...")
                retry_wait = (
                    min(0.34, self.config.same_mob_retry_sec)
                    if (moved and frame.walk_box is None)
                    else self.config.same_mob_retry_sec
                )
                if (now - self._last_mob_click_time) < retry_wait:
                    return Action("none", reason="Aguardando confirmação do alvo...")
            elif (
                self._last_action_was_mob_click
                and not walk_just_arrived
                and (now - self._last_mob_click_time)
                < (min(0.45, self.config.same_mob_retry_sec) if self._last_mob_click_dist <= max_range else 0.26)
            ):
                return Action("none", reason="Aguardando confirmação do alvo...")
            if walk_just_arrived or (now - self._last_click) >= self.config.click_cooldown:
                stale_slots = [k for k, (_, ts) in self._slot_click_counts.items() if (now - ts) > 8.0]
                for k in stale_slots:
                    del self._slot_click_counts[k]
                prev_cnt, _ = self._slot_click_counts.get(slot, (0, 0.0))
                stationary_retry = (
                    slot == self._pending_attack_slot
                    and (
                        self._pending_attack_xy is None
                        or hypot(cand.x - self._pending_attack_xy[0], cand.y - self._pending_attack_xy[1])
                        < frame.tile_px * 0.45
                    )
                )
                new_cnt = prev_cnt + 1
                self._slot_click_counts[slot] = (new_cnt, now)
                if stationary_retry:
                    self._pending_attack_clicks = new_cnt
                    if self._pending_attack_hp is None or cand.hp_pct < self._pending_attack_hp:
                        self._pending_attack_hp = cand.hp_pct
                else:
                    self._pending_attack_slot = slot
                    self._pending_attack_clicks = new_cnt
                    self._pending_attack_hp = cand.hp_pct
                    self._pending_attack_xy = (float(cand.x), float(cand.y))
                click_x, click_y = _aim_point(cand, for_walk=False)
                self._clear_walk_state()
                self._approach_mob_attempts = 0
                self._approach_mob_best_dist = None
                self._approach_mob_slot = None
                self._last_click = now
                self._last_mob_click_slot = slot
                self._last_mob_click_xy = (float(click_x), float(click_y))
                self._last_mob_click_sig = frame.terrain_sig
                self._last_mob_click_time = now
                self._last_mob_click_dist = cand.dist_tiles
                self._last_action_was_mob_click = True
                self._approach_arrived_at = -1e9
                self._last_combat = now
                self._target_start = now
                self._last_progress = now
                self._strong_kill_active = False
                self._walk_status = ""
                return Action(
                    "click",
                    click_x,
                    click_y,
                    reason=f"Atacar ({cand.dist_tiles:.1f}t, HP {cand.hp_pct:.0%})",
                )
            return Action("none", reason="Aguardando pós-clique")

        hold_adjacent_click = (
            self._last_action_was_mob_click
            and self._last_mob_click_dist <= max_range
            and (now - self._last_mob_click_time) < self.config.same_mob_retry_sec
        )
        nearby_pick = (
            _pick_distant_mob()
            if (
                self.config.idle_patrol
                and self.config.nav_mode != "spot"
                and self._pending_walk_sig is None
                and not hold_adjacent_click
            )
            else None
        )
        # Prioriza atacar/aproximar inimigo proximo antes de ficar clicando no botao de loot fora de combate
        if not hold_adjacent_click and (nearby_pick is None or nearby_pick[0].dist_tiles > 4.5):
            loot_act = self._try_loot_hand(frame, now)
            if loot_act is not None:
                return loot_act

        if walk_done_status:
            if self.config.idle_patrol and self.config.nav_mode != "spot":
                pick = nearby_pick if nearby_pick is not None else (None if hold_adjacent_click else _pick_distant_mob())
                if pick is not None:
                    return _approach_distant_mob(pick)
                if awaiting_mob_confirm:
                    return Action("none", reason="Aguardando confirmação do alvo...")
                return _emit_safe_walk(walk_done_status)
            return Action("none", reason=walk_done_status)

        if (now - self._last_click) < self.config.click_cooldown:
            return Action("none", reason="Aguardando pós-clique")

        if (
            self.config.idle_patrol
            and self.config.nav_mode != "spot"
            and self._pending_walk_sig is None
        ):
            pick = nearby_pick
            if pick is not None and (pick[0].dist_tiles <= 3.1 or prev_frame_ts > -1e8):
                return _approach_distant_mob(pick)
            if awaiting_mob_confirm:
                return Action("none", reason="Aguardando confirmação do alvo...")
            patrol_wait = 0.15 if (now - self._just_killed_at) < 2.0 else self.config.idle_patrol_sec
            if (now - self._last_combat) >= patrol_wait:
                return _emit_safe_walk()

        loot_act = self._try_loot_hand(frame, now)
        if loot_act is not None:
            return loot_act

        return Action("none", reason="Procurando inimigos...")
