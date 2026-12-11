extends Node3D
class_name WarehouseView

const CELL_SIZE: float = 1.4
const FLOOR_THICKNESS: float = 0.12
const ROBOT_COLORS = [
	Color("#4cc9f0"),
	Color("#f72585"),
	Color("#80ed99"),
	Color("#c77dff"),
]

var _built: bool = false
var _grid_size: int = 15
var _robot_nodes: Array[Node3D] = []
var _cargo_anchors_by_id: Dictionary = {}
var _resource_nodes: Array[Node3D] = []
var _robot_tweens: Array[Variant] = []
var _resource_tweens: Array[Variant] = []
var _resource_statuses: Array[String] = []
var _carried_resource_carriers: Array[int] = []
var _carry_lift_offsets: Array[float] = []
var _last_yaw: Array[float] = []
var _robot_positioned: Array[bool] = []
var _station_position: Vector2i = Vector2i(7, 7)


static func robot_color_for(agent_id: int) -> Color:
	return ROBOT_COLORS[posmod(agent_id, ROBOT_COLORS.size())]


func _ready() -> void:
	set_process(true)


func apply_state(state: Dictionary) -> void:
	if not _built:
		_build_warehouse(state)
	_update_robots(state)
	_update_resources(state)


func _process(_delta: float) -> void:
	sync_carried_resources()


func sync_carried_resources() -> void:
	# Keep this explicit so the client can synchronize cargo immediately after
	# applying a WebSocket state, as well as on every rendered frame.
	for index in range(_resource_nodes.size()):
		var carrier_id := _carried_resource_carriers[index]
		if carrier_id < 0 or not _cargo_anchors_by_id.has(carrier_id):
			continue
		var cargo_anchor: Marker3D = _cargo_anchors_by_id[carrier_id]
		var resource: Node3D = _resource_nodes[index]
		resource.global_position = cargo_anchor.global_position + Vector3.UP * _carry_lift_offsets[index]
		resource.global_rotation = cargo_anchor.global_rotation


func grid_to_world(coordinate: Array, height: float = 0.0) -> Vector3:
	return Vector3(float(coordinate[0]) * CELL_SIZE, height, float(coordinate[1]) * CELL_SIZE)


func _build_warehouse(state: Dictionary) -> void:
	_grid_size = int(state.get("grid_size", 15))
	_station_position = _to_grid_coordinate(state.get("delivery_station", [7, 7]))
	_build_floor()
	_build_obstacles(state.get("obstacles", []))
	_build_delivery_station()
	_build_lighting_and_camera()
	_build_robots(state.get("robots", []))
	_build_resources(state.get("resources", []))
	_built = true


func _to_grid_coordinate(coordinate: Array) -> Vector2i:
	return Vector2i(int(coordinate[0]), int(coordinate[1]))


func _cell_center(x: int, y: int, height: float = 0.0) -> Vector3:
	return Vector3(float(x) * CELL_SIZE, height, float(y) * CELL_SIZE)


func _make_material(color: Color, roughness: float = 0.82, metallic: float = 0.0) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	material.roughness = roughness
	material.metallic = metallic
	return material


func _add_box(parent: Node3D, size: Vector3, position: Vector3, material: Material, node_name: String = "Mesh") -> MeshInstance3D:
	var mesh_instance := MeshInstance3D.new()
	mesh_instance.name = node_name
	var box := BoxMesh.new()
	box.size = size
	mesh_instance.mesh = box
	mesh_instance.material_override = material
	mesh_instance.position = position
	parent.add_child(mesh_instance)
	return mesh_instance


func _add_cylinder(parent: Node3D, radius: float, height: float, position: Vector3, material: Material, node_name: String = "Mesh") -> MeshInstance3D:
	var mesh_instance := MeshInstance3D.new()
	mesh_instance.name = node_name
	var cylinder := CylinderMesh.new()
	cylinder.top_radius = radius
	cylinder.bottom_radius = radius
	cylinder.height = height
	cylinder.radial_segments = 12
	mesh_instance.mesh = cylinder
	mesh_instance.material_override = material
	mesh_instance.position = position
	parent.add_child(mesh_instance)
	return mesh_instance


func _build_floor() -> void:
	var floor_a := _make_material(Color("#293744"))
	var floor_b := _make_material(Color("#303f4c"))
	for y in range(_grid_size):
		for x in range(_grid_size):
			var material: Material = floor_a if (x + y) % 2 == 0 else floor_b
			_add_box(
				self,
				Vector3(CELL_SIZE * 0.975, FLOOR_THICKNESS, CELL_SIZE * 0.975),
				_cell_center(x, y, -FLOOR_THICKNESS * 0.5),
				material,
				"Floor_%02d_%02d" % [x, y]
			)


func _build_obstacles(obstacles: Array) -> void:
	var shelf_material := _make_material(Color("#66717a"), 0.72, 0.08)
	var shelf_top_material := _make_material(Color("#87919a"), 0.7, 0.05)
	for coordinate in obstacles:
		if not (coordinate is Array) or coordinate.size() < 2:
			continue
		var x := int(coordinate[0])
		var y := int(coordinate[1])
		var block := Node3D.new()
		block.name = "Shelf_%02d_%02d" % [x, y]
		add_child(block)
		_add_box(block, Vector3(CELL_SIZE * 0.82, 1.35, CELL_SIZE * 0.82), Vector3(0.0, 0.675, 0.0), shelf_material, "ShelfBody")
		_add_box(block, Vector3(CELL_SIZE * 0.88, 0.12, CELL_SIZE * 0.88), Vector3(0.0, 1.39, 0.0), shelf_top_material, "ShelfCap")
		block.position = _cell_center(x, y)


func _build_delivery_station() -> void:
	var base_material := _make_material(Color("#167ca3"), 0.45, 0.18)
	var inset_material := _make_material(Color("#48cae4"), 0.38, 0.12)
	_add_box(
		self,
		Vector3(CELL_SIZE * 0.92, 0.16, CELL_SIZE * 0.92),
		_cell_center(_station_position.x, _station_position.y, 0.04),
		base_material,
		"DeliveryPlatform"
	)
	_add_box(
		self,
		Vector3(CELL_SIZE * 0.46, 0.025, CELL_SIZE * 0.46),
		_cell_center(_station_position.x, _station_position.y, 0.135),
		inset_material,
		"DeliveryMark"
	)
	var post_material := _make_material(Color("#b9f4ff"), 0.32, 0.15)
	_add_box(
		self,
		Vector3(0.07, 0.5, 0.07),
		_cell_center(_station_position.x, _station_position.y, 0.38),
		post_material,
		"StationMarker"
	)


func _build_lighting_and_camera() -> void:
	var world_environment := WorldEnvironment.new()
	var environment := Environment.new()
	environment.background_mode = Environment.BG_COLOR
	environment.background_color = Color("#111923")
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.ambient_light_color = Color("#93a9bd")
	environment.ambient_light_energy = 0.72
	world_environment.environment = environment
	add_child(world_environment)

	var sunlight := DirectionalLight3D.new()
	sunlight.name = "Sunlight"
	sunlight.rotation_degrees = Vector3(-52.0, -32.0, 0.0)
	sunlight.light_color = Color("#fff0d6")
	sunlight.light_energy = 1.25
	sunlight.shadow_enabled = true
	add_child(sunlight)

	var center := Vector3(float(_grid_size - 1) * CELL_SIZE * 0.5, 0.0, float(_grid_size - 1) * CELL_SIZE * 0.5)
	var view_center := center + Vector3(-4.0, 0.0, 0.0)
	var camera := Camera3D.new()
	camera.name = "WarehouseCamera"
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = float(_grid_size) * CELL_SIZE * 1.2
	add_child(camera)
	camera.position = view_center + Vector3(0.0, 27.0, 26.0)
	camera.look_at(view_center, Vector3.UP)
	camera.make_current()


func _build_robots(robot_states: Array) -> void:
	var top_material := _make_material(Color("#e9f4fa"), 0.4, 0.12)
	var sensor_material := _make_material(Color("#17212b"), 0.3, 0.1)
	for index in range(robot_states.size()):
		var robot_state: Dictionary = robot_states[index]
		var agent_id := int(robot_state.get("id", index))
		var robot := Node3D.new()
		robot.name = "Robot_%d" % agent_id
		add_child(robot)
		var body_material := _make_material(robot_color_for(index), 0.48, 0.16)
		_add_cylinder(robot, 0.39, 0.48, Vector3(0.0, 0.3, 0.0), body_material, "Body")
		_add_box(robot, Vector3(0.45, 0.1, 0.43), Vector3(0.0, 0.56, 0.0), body_material, "Shoulder")
		_add_cylinder(robot, 0.19, 0.13, Vector3(0.0, 0.69, 0.0), top_material, "SensorMount")
		_add_cylinder(robot, 0.075, 0.08, Vector3(0.0, 0.78, 0.0), sensor_material, "Sensor")
		_add_box(robot, Vector3(0.18, 0.1, 0.19), Vector3(0.0, 0.59, -0.29), top_material, "DirectionNose")
		var cargo_anchor := Marker3D.new()
		cargo_anchor.name = "CargoAnchor"
		cargo_anchor.position = Vector3(0.0, 0.96, -0.08)
		robot.add_child(cargo_anchor)
		_robot_nodes.append(robot)
		_cargo_anchors_by_id[agent_id] = cargo_anchor
		_robot_tweens.append(null)
		_last_yaw.append(0.0)
		_robot_positioned.append(false)


func _create_resource_model(resource_state: Dictionary, index: int) -> Node3D:
	var resource := Node3D.new()
	resource.name = "Resource_%d" % int(resource_state.get("id", index))
	add_child(resource)
	var is_heavy := str(resource_state.get("type", "standard")) == "heavy"
	var crate_color := Color("#dc8b37") if is_heavy else Color("#e4b83f")
	var crate_material := _make_material(crate_color, 0.76, 0.02)
	var trim_material := _make_material(Color("#6a4928"), 0.86)
	var crate_size := Vector3(0.58, 0.58, 0.58) if is_heavy else Vector3(0.43, 0.43, 0.43)
	_add_box(resource, crate_size, Vector3(0.0, crate_size.y * 0.5, 0.0), crate_material, "Crate")
	_add_box(resource, Vector3(crate_size.x * 0.16, crate_size.y * 1.02, crate_size.z * 1.04), Vector3(0.0, crate_size.y * 0.5, 0.0), trim_material, "CrateBand")
	var reserved_marker := _add_cylinder(resource, 0.1, 0.09, Vector3(0.0, crate_size.y + 0.1, 0.0), _make_material(Color("#5eead4"), 0.3, 0.1), "ReservedMarker")
	reserved_marker.visible = false
	resource.set_meta("reserved_marker", reserved_marker)
	resource.set_meta("crate_height", crate_size.y)
	_resource_nodes.append(resource)
	_resource_tweens.append(null)
	_resource_statuses.append(str(resource_state.get("status", "available")))
	_carried_resource_carriers.append(-1)
	_carry_lift_offsets.append(0.0)
	return resource


func _build_resources(resource_states: Array) -> void:
	for index in range(resource_states.size()):
		_create_resource_model(resource_states[index], index)


func _update_robots(state: Dictionary) -> void:
	var robots: Array = state.get("robots", [])
	for index in range(min(robots.size(), _robot_nodes.size())):
		var robot_state: Dictionary = robots[index]
		var robot: Node3D = _robot_nodes[index]
		var target := grid_to_world(robot_state.get("position", [0, 0]), 0.06)
		if not _robot_positioned[index]:
			robot.position = target
			_robot_positioned[index] = true
		elif robot.position.distance_squared_to(target) > 0.0001:
			if _robot_tweens[index] != null and _robot_tweens[index].is_valid():
				_robot_tweens[index].kill()
			_robot_tweens[index] = create_tween()
			_robot_tweens[index].set_trans(Tween.TRANS_SINE).set_ease(Tween.EASE_IN_OUT)
			_robot_tweens[index].tween_property(robot, "position", target, 0.15)

		var action: Variant = robot_state.get("last_action")
		if action is Dictionary:
			var action_name := str(action.get("name", ""))
			var target_yaw: Variant = _yaw_for_action(action_name)
			if target_yaw != null and not is_equal_approx(_last_yaw[index], float(target_yaw)):
				_last_yaw[index] = float(target_yaw)
				var rotation_tween := create_tween()
				rotation_tween.set_trans(Tween.TRANS_SINE).set_ease(Tween.EASE_OUT)
				rotation_tween.tween_property(robot, "rotation:y", _last_yaw[index], 0.15)


func _yaw_for_action(action_name: String) -> Variant:
	match action_name:
		"UP":
			return 0.0
		"DOWN":
			return PI
		"LEFT":
			return PI * 0.5
		"RIGHT":
			return -PI * 0.5
		_:
			return null


func _update_resources(state: Dictionary) -> void:
	var resources: Array = state.get("resources", [])
	var robots: Array = state.get("robots", [])
	for index in range(min(resources.size(), _resource_nodes.size())):
		var resource_state: Dictionary = resources[index]
		var resource: Node3D = _resource_nodes[index]
		var status := str(resource_state.get("status", "available"))
		var previous_status := _resource_statuses[index]
		var marker: MeshInstance3D = resource.get_meta("reserved_marker")
		marker.visible = status == "reserved"
		resource.visible = true
		match status:
			"available", "reserved":
				var was_carried := _carried_resource_carriers[index] >= 0
				_carried_resource_carriers[index] = -1
				_carry_lift_offsets[index] = 0.0
				var available_position := grid_to_world(resource_state.get("position", [0, 0]), 0.02)
				if previous_status == "carried" or was_carried:
					_animate_resource(index, available_position, 0.24)
				else:
					resource.position = available_position
			"carried":
				var carrier_id := _find_carrier_id(resource_state, robots)
				if carrier_id >= 0 and _cargo_anchors_by_id.has(carrier_id):
					if _carried_resource_carriers[index] != carrier_id or previous_status != "carried":
						_carried_resource_carriers[index] = carrier_id
						_animate_pickup(index)
				else:
					_carried_resource_carriers[index] = -1
					_carry_lift_offsets[index] = 0.0
					resource.position = grid_to_world(resource_state.get("position", [0, 0]), 0.02)
			"delivered":
				var station_offset := Vector3((index % 2) * 0.42 - 0.21, 0.02, floori(float(index) / 2.0) * 0.42 - 0.21)
				var delivered_position := _cell_center(_station_position.x, _station_position.y) + station_offset
				var was_carried := _carried_resource_carriers[index] >= 0
				_carried_resource_carriers[index] = -1
				_carry_lift_offsets[index] = 0.0
				if previous_status != "delivered" or was_carried:
					_animate_resource(index, delivered_position, 0.42)
				elif not _resource_tween_active(index) and resource.position.distance_squared_to(delivered_position) > 0.001:
					resource.position = delivered_position
			_:
				_carried_resource_carriers[index] = -1
				_carry_lift_offsets[index] = 0.0
				resource.position = grid_to_world(resource_state.get("position", [0, 0]), 0.02)
		_resource_statuses[index] = status


func _resource_tween_active(index: int) -> bool:
	return _resource_tweens[index] != null and _resource_tweens[index].is_valid()


func _animate_pickup(index: int) -> void:
	if _resource_tween_active(index):
		_resource_tweens[index].kill()
	_carry_lift_offsets[index] = -0.82
	_resource_tweens[index] = create_tween()
	_resource_tweens[index].set_trans(Tween.TRANS_SINE).set_ease(Tween.EASE_OUT)
	_resource_tweens[index].tween_method(
		Callable(self, "_set_carry_lift_offset").bind(index),
		-0.82,
		0.0,
		0.38
	)


func _set_carry_lift_offset(value: float, index: int) -> void:
	_carry_lift_offsets[index] = value


func _find_carrier_id(resource_state: Dictionary, robots: Array) -> int:
	var resource_id := int(resource_state.get("id", -1))
	for index in range(robots.size()):
		var carried_resource: Variant = robots[index].get("carrying_resource")
		if _is_numeric_id(carried_resource) and int(carried_resource) == resource_id:
			var agent_id := int(robots[index].get("id", index))
			if _cargo_anchors_by_id.has(agent_id):
				return agent_id

	var carrier_id: Variant = resource_state.get("carrier")
	if _is_numeric_id(carrier_id) and _cargo_anchors_by_id.has(int(carrier_id)):
		return int(carrier_id)
	return -1


func _is_numeric_id(value: Variant) -> bool:
	return typeof(value) == TYPE_INT or typeof(value) == TYPE_FLOAT


func _animate_resource(index: int, target: Vector3, duration: float) -> void:
	if _resource_tween_active(index):
		_resource_tweens[index].kill()
	var resource: Node3D = _resource_nodes[index]
	_resource_tweens[index] = resource.create_tween()
	_resource_tweens[index].set_trans(Tween.TRANS_SINE).set_ease(Tween.EASE_IN_OUT)
	_resource_tweens[index].tween_property(resource, "position", target, duration)
