extends Node3D

const DEFAULT_SERVER_URL: String = "ws://127.0.0.1:8765"
const REQUIRED_PROTOCOL_VERSION: int = 1

@onready var warehouse_view = $WarehouseView

var socket: WebSocketPeer
var server_metadata: Dictionary = {}
var latest_state: Dictionary = {}
var awaiting_response: bool = false
var is_playing: bool = false
var has_state: bool = false
var playback_interval: float = 0.5
var playback_elapsed: float = 0.0
var _last_socket_state: int = WebSocketPeer.STATE_CLOSED

var _connection_label: Label
var _error_label: Label
var _episode_label: Label
var _robots_label: Array[Label] = []
var _resources_label: Array[Label] = []
var _play_button: Button
var _pause_button: Button
var _speed_label: Label


func _ready() -> void:
	_build_hud()
	_connect_socket()


func _process(delta: float) -> void:
	if socket == null:
		return

	socket.poll()
	var socket_state := socket.get_ready_state()
	if socket_state == WebSocketPeer.STATE_OPEN and _last_socket_state != WebSocketPeer.STATE_OPEN:
		_connection_label.text = "Connection: connected; waiting for server state"
	elif socket_state == WebSocketPeer.STATE_CLOSED and _last_socket_state != WebSocketPeer.STATE_CLOSED:
		is_playing = false
		awaiting_response = false
		var reason := socket.get_close_reason()
		var code := socket.get_close_code()
		_connection_label.text = "Connection: disconnected (%d)%s" % [code, " — " + reason if not reason.is_empty() else ""]
		_update_play_buttons()
	_last_socket_state = socket_state

	if socket_state == WebSocketPeer.STATE_OPEN:
		while socket.get_available_packet_count() > 0:
			var packet: PackedByteArray = socket.get_packet()
			if not socket.was_string_packet():
				_show_error("Received a binary WebSocket frame; expected JSON text.")
				awaiting_response = false
				continue
			_handle_packet(packet.get_string_from_utf8())

	# Resource transforms follow the carrier anchor, not the last network
	# snapshot. Synchronize after packet handling and on every client frame.
	warehouse_view.sync_carried_resources()

	if is_playing and not awaiting_response and has_state and not bool(latest_state.get("done", false)):
		playback_elapsed += delta
		if playback_elapsed >= playback_interval:
			playback_elapsed = 0.0
			_send_command({"type": "step"})


func _build_hud() -> void:
	var canvas := CanvasLayer.new()
	canvas.name = "HUD"
	add_child(canvas)

	var viewport_control := Control.new()
	viewport_control.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	viewport_control.mouse_filter = Control.MOUSE_FILTER_PASS
	canvas.add_child(viewport_control)

	var panel := PanelContainer.new()
	panel.name = "InformationPanel"
	panel.position = Vector2(18.0, 18.0)
	panel.size = Vector2(392.0, 650.0)
	panel.custom_minimum_size = Vector2(392.0, 0.0)
	var panel_style := StyleBoxFlat.new()
	panel_style.bg_color = Color("#101923e8")
	panel_style.border_color = Color("#526678")
	panel_style.set_border_width_all(1)
	panel_style.set_corner_radius_all(9)
	panel_style.set_content_margin_all(12.0)
	panel.add_theme_stylebox_override("panel", panel_style)
	viewport_control.add_child(panel)

	var content_margin := MarginContainer.new()
	content_margin.add_theme_constant_override("margin_left", 2)
	content_margin.add_theme_constant_override("margin_right", 2)
	content_margin.add_theme_constant_override("margin_top", 2)
	content_margin.add_theme_constant_override("margin_bottom", 2)
	panel.add_child(content_margin)

	var column := VBoxContainer.new()
	column.add_theme_constant_override("separation", 6)
	content_margin.add_child(column)

	var title := _make_label("WAREHOUSE MARL", 20, Color("#e9f1f8"))
	column.add_child(title)
	_connection_label = _make_label("Connection: connecting…", 12, Color("#89dceb"))
	column.add_child(_connection_label)
	column.add_child(_make_label("Server: " + DEFAULT_SERVER_URL, 11, Color("#b5c3cf")))
	var reconnect_button := _make_button("Connect / Reconnect")
	reconnect_button.pressed.connect(_connect_socket)
	column.add_child(reconnect_button)
	_error_label = _make_label("", 11, Color("#ff8b8b"))
	_error_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	column.add_child(_error_label)
	column.add_child(_make_separator())

	column.add_child(_make_section_heading("EPISODE"))
	_episode_label = _make_label("Waiting for Python state…", 12, Color("#d7e1ea"))
	_episode_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	column.add_child(_episode_label)
	column.add_child(_make_separator())

	column.add_child(_make_section_heading("ROBOTS"))
	for agent_id in range(4):
		var robot_line := _make_label("Robot %d · waiting for state" % agent_id, 11, WarehouseView.robot_color_for(agent_id))
		column.add_child(robot_line)
		_robots_label.append(robot_line)
	column.add_child(_make_separator())

	column.add_child(_make_section_heading("RESOURCES"))
	for resource_id in range(4):
		var resource_line := _make_label("Resource %d · waiting for state" % resource_id, 10, Color("#e8c77a"))
		column.add_child(resource_line)
		_resources_label.append(resource_line)
	column.add_child(_make_separator())

	column.add_child(_make_section_heading("PLAYBACK"))
	var button_row := HBoxContainer.new()
	button_row.add_theme_constant_override("separation", 6)
	_play_button = _make_button("Play")
	_pause_button = _make_button("Pause")
	var step_button := _make_button("Step")
	var reset_button := _make_button("Reset")
	_play_button.pressed.connect(_on_play_pressed)
	_pause_button.pressed.connect(_on_pause_pressed)
	step_button.pressed.connect(_on_step_pressed)
	reset_button.pressed.connect(_on_reset_pressed)
	button_row.add_child(_play_button)
	button_row.add_child(_pause_button)
	button_row.add_child(step_button)
	button_row.add_child(reset_button)
	column.add_child(button_row)

	var speed_row := HBoxContainer.new()
	speed_row.add_theme_constant_override("separation", 8)
	_speed_label = _make_label("Speed: 2.0 steps/s", 11, Color("#b5c3cf"))
	_speed_label.custom_minimum_size = Vector2(125.0, 0.0)
	speed_row.add_child(_speed_label)
	var speed_slider := HSlider.new()
	speed_slider.min_value = 0.25
	speed_slider.max_value = 6.0
	speed_slider.step = 0.25
	speed_slider.value = 2.0
	speed_slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	speed_slider.value_changed.connect(_on_speed_changed)
	speed_row.add_child(speed_slider)
	column.add_child(speed_row)

	_update_play_buttons()


func _make_label(text_value: String, font_size: int, color: Color) -> Label:
	var label := Label.new()
	label.text = text_value
	label.add_theme_font_size_override("font_size", font_size)
	label.add_theme_color_override("font_color", color)
	return label


func _make_button(text_value: String) -> Button:
	var button := Button.new()
	button.text = text_value
	button.custom_minimum_size = Vector2(0.0, 32.0)
	button.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	return button


func _make_section_heading(text_value: String) -> Label:
	return _make_label(text_value, 13, Color("#8cbed6"))


func _make_separator() -> HSeparator:
	var separator := HSeparator.new()
	return separator


func _connect_socket() -> void:
	if socket != null and socket.get_ready_state() != WebSocketPeer.STATE_CLOSED:
		socket.close()
	socket = WebSocketPeer.new()
	server_metadata.clear()
	latest_state.clear()
	has_state = false
	awaiting_response = false
	is_playing = false
	playback_elapsed = 0.0
	_last_socket_state = WebSocketPeer.STATE_CLOSED
	_error_label.text = ""
	_connection_label.text = "Connection: connecting to Python…"
	_update_play_buttons()
	var error: Error = socket.connect_to_url(DEFAULT_SERVER_URL)
	if error != OK:
		_show_error("Connection failed to start (error %d). Check that the Python server is running." % error)
		_connection_label.text = "Connection: unavailable"
		return
	_last_socket_state = socket.get_ready_state()


func _handle_packet(packet_text: String) -> void:
	var parsed: Variant = JSON.parse_string(packet_text)
	if not (parsed is Dictionary):
		_show_error("Received malformed JSON or a non-object message.")
		awaiting_response = false
		return
	var message: Dictionary = parsed
	var message_type := str(message.get("type", ""))
	match message_type:
		"hello":
			_handle_hello(message)
		"state":
			_handle_state(message)
		"error":
			_show_error(str(message.get("error", "Python server reported an error.")))
			awaiting_response = false
			is_playing = false
			_update_play_buttons()
		_:
			_show_error("Unknown server message type: %s" % message_type)
			awaiting_response = false


func _handle_hello(message: Dictionary) -> void:
	if int(message.get("protocol_version", -1)) != REQUIRED_PROTOCOL_VERSION:
		_show_error("Unsupported protocol version %s; this client requires version 1." % str(message.get("protocol_version", "missing")))
		_connection_label.text = "Connection: incompatible server"
		if socket != null:
			socket.close(1002, "Unsupported protocol version")
		return
	server_metadata = message.duplicate(true)
	var mode := str(message.get("policy_mode", "unknown"))
	_connection_label.text = "Connection: live · %s policy · update %s" % [mode, str(message.get("checkpoint_update", "unknown"))]


func _handle_state(message: Dictionary) -> void:
	if not message.has("robots") or not message.has("resources") or not message.has("step"):
		_show_error("State message is missing required warehouse fields.")
		awaiting_response = false
		return
	latest_state = message.duplicate(true)
	has_state = true
	warehouse_view.apply_state(latest_state)
	_update_hud(latest_state)
	awaiting_response = false
	if bool(latest_state.get("done", false)):
		is_playing = false
		playback_elapsed = 0.0
		_update_play_buttons()


func _send_command(command: Dictionary) -> void:
	if socket == null or socket.get_ready_state() != WebSocketPeer.STATE_OPEN:
		_show_error("The Python WebSocket is not connected.")
		is_playing = false
		_update_play_buttons()
		return
	if awaiting_response:
		return
	if not has_state:
		_show_error("Waiting for the initial Python state.")
		return
	var error: Error = socket.send_text(JSON.stringify(command))
	if error != OK:
		_show_error("Could not send command (error %d)." % error)
		is_playing = false
		_update_play_buttons()
		return
	awaiting_response = true


func _on_play_pressed() -> void:
	if has_state and not bool(latest_state.get("done", false)):
		is_playing = true
		playback_elapsed = 0.0
		_update_play_buttons()


func _on_pause_pressed() -> void:
	is_playing = false
	playback_elapsed = 0.0
	_update_play_buttons()


func _on_step_pressed() -> void:
	_send_command({"type": "step"})


func _on_reset_pressed() -> void:
	is_playing = false
	playback_elapsed = 0.0
	_update_play_buttons()
	_send_command({"type": "reset"})


func _on_speed_changed(value: float) -> void:
	playback_interval = 1.0 / maxf(value, 0.25)
	_speed_label.text = "Speed: %.2f steps/s" % value


func _update_play_buttons() -> void:
	if _play_button == null:
		return
	_play_button.disabled = is_playing or not has_state or bool(latest_state.get("done", false))
	_pause_button.disabled = not is_playing


func _show_error(message: String) -> void:
	_error_label.text = "Error: " + message


func _update_hud(state: Dictionary) -> void:
	var maximum_steps := int(server_metadata.get("max_episode_length", 200))
	var mission_status := "RUNNING"
	if bool(state.get("mission_completed", false)):
		mission_status = "COMPLETED"
	elif bool(state.get("done", false)):
		mission_status = "TIME LIMIT"
	var reward_parts: Dictionary = state.get("reward_components", {})
	_episode_label.text = "Episode %d · Step %d / %d\nReturn %+.3f · Last reward %+.3f\nBase %+.3f · Events %+.3f · Complete %+.3f · PBRS %+.3f\nMission: %s" % [
		int(state.get("episode_id", 0)),
		int(state.get("step", 0)),
		maximum_steps,
		float(state.get("episode_return", 0.0)),
		float(state.get("team_reward", 0.0)),
		float(reward_parts.get("base_step", 0.0)),
		float(reward_parts.get("events", 0.0)),
		float(reward_parts.get("mission_completion", 0.0)),
		float(reward_parts.get("pbrs", 0.0)),
		mission_status,
	]

	var robots: Array = state.get("robots", [])
	for index in range(min(robots.size(), _robots_label.size())):
		var robot: Dictionary = robots[index]
		var position: Array = robot.get("position", [0, 0])
		var carried: Variant = robot.get("carrying_resource")
		var carrying_text := "none" if carried == null else "R%d" % int(carried)
		var role_text := str(robot.get("role", "free")).capitalize()
		var action: Variant = robot.get("last_action")
		var action_name := "—" if not (action is Dictionary) else str(action.get("name", "—"))
		_robots_label[index].text = "R%d   (%d, %d)   %s   carrying %s   ·   %s" % [
			int(robot.get("id", index)), int(position[0]), int(position[1]), role_text, carrying_text, action_name
		]

	var resources: Array = state.get("resources", [])
	for index in range(min(resources.size(), _resources_label.size())):
		var resource: Dictionary = resources[index]
		var carrier: Variant = resource.get("carrier")
		var owner: Variant = resource.get("owner")
		var supporter: Variant = resource.get("supporter")
		var carrier_text := "—" if carrier == null else str(carrier)
		var owner_text := "—" if owner == null else str(owner)
		var supporter_text := "—" if supporter == null else str(supporter)
		var resource_type := str(resource.get("type", "unknown")).capitalize()
		_resources_label[index].text = "R%d %s · %s · C%s O%s S%s · %s" % [
			int(resource.get("id", index)),
			resource_type,
			str(resource.get("status", "unknown")),
			carrier_text,
			owner_text,
			supporter_text,
			str(resource.get("collaboration_status", "none")),
		]

	_update_play_buttons()
