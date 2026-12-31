"""
@file: jps.py
@author: Wu Maojia, Yang Haodong
@update: 2025.10.16
"""
from typing import Union, List, Tuple, Dict, Any
import heapq
from itertools import product

import numpy as np

from python_motion_planning.common import BaseMap, Grid, Node, TYPES
from python_motion_planning.common.env.map.grid import _njit, _grid_flat_index, _grid_is_expandable
from python_motion_planning.path_planner.graph_search.a_star import AStar


@_njit(cache=True)
def _jps_has_forced_neighbor(
    point: np.ndarray,
    src_point: np.ndarray,
    direction: np.ndarray,
    offsets: np.ndarray,
    shape: np.ndarray,
    type_map: np.ndarray,
    esdf: np.ndarray,
    obstacle_type: int,
    inflation_type: int,
    strict_collision: bool,
) -> bool:
    dim = point.size
    neighbor = np.empty(dim, dtype=np.int64)
    corner = np.empty(dim, dtype=np.int64)

    for i in range(offsets.shape[0]):
        is_part = True
        for d in range(dim):
            offset = offsets[i, d]
            if offset != 0 and offset != direction[d]:
                is_part = False
            neighbor[d] = point[d] + offset
            # First step of the detour: both moves together, limited to one cell.
            corner[d] = src_point[d] + max(-1, min(1, direction[d] + offset))

        # Neighbors in (a part of) the direction are found by jumping on.
        if is_part or not _grid_is_expandable(
            neighbor, point, True, shape, type_map, esdf, obstacle_type, inflation_type, strict_collision
        ):
            continue

        # The detour is never longer than the way over the point. If it is blocked, the neighbor is forced.
        if not _grid_is_expandable(
            corner, src_point, True, shape, type_map, esdf, obstacle_type, inflation_type, strict_collision
        ) or not _grid_is_expandable(
            neighbor, corner, True, shape, type_map, esdf, obstacle_type, inflation_type, strict_collision
        ):
            return True

    return False


@_njit(cache=True)
def _jps_jump(
    point: np.ndarray,
    direction: np.ndarray,
    goal: np.ndarray,
    offsets: np.ndarray,
    known_jumps: np.ndarray,
    shape: np.ndarray,
    type_map: np.ndarray,
    esdf: np.ndarray,
    obstacle_type: int,
    inflation_type: int,
    strict_collision: bool,
) -> int:
    dim = point.size
    current = point.copy()
    last_point = np.empty(dim, dtype=np.int64)
    sub_direction = np.empty(dim, dtype=np.int64)

    direction_mask = 0
    direction_idx = 0
    for d in range(dim):
        direction_idx = direction_idx * 3 + direction[d] + 1
        if direction[d] != 0:
            direction_mask |= 1 << d
    jumps = known_jumps[direction_idx]

    steps = 0
    jump = 0
    while jump == 0:
        for d in range(dim):
            last_point[d] = current[d]
            current[d] += direction[d]

        if not _grid_is_expandable(
            current, last_point, True, shape, type_map, esdf, obstacle_type, inflation_type, strict_collision
        ):
            jump = -1
            break

        steps += 1
        known = jumps[_grid_flat_index(current, shape)]
        if known != 0:
            jump = steps + known - 1 if known > 0 else -1
        elif np.array_equal(current, goal) or _jps_has_forced_neighbor(
            current, last_point, direction, offsets,
            shape, type_map, esdf, obstacle_type, inflation_type, strict_collision,
        ):
            jump = steps
        else:
            # A diagonal direction also stops where a jump in a part of it finds a jump point.
            subset = (direction_mask - 1) & direction_mask
            while subset and jump == 0:
                for d in range(dim):
                    sub_direction[d] = direction[d] if subset & (1 << d) else 0
                if _jps_jump(
                    current, sub_direction, goal, offsets, known_jumps,
                    shape, type_map, esdf, obstacle_type, inflation_type, strict_collision,
                ) > 0:
                    jump = steps
                subset = (subset - 1) & direction_mask

    # All points on the way lead to the same jump point.
    current[:] = point
    for step in range(1, steps + 1):
        for d in range(dim):
            current[d] += direction[d]
        jumps[_grid_flat_index(current, shape)] = jump - step + 1 if jump > 0 else -1

    return jump


class JPS(AStar):
    """
    Class for Jump Point Search (JPS) path planner.

    JPS is an optimization of the A* algorithm that identifies jump points to reduce the number of nodes 
    that need to be explored, significantly improving pathfinding efficiency on grid maps.

    This implementation does not support non-diagonal option.

    Args:
        *args: see the parent class.
        **kwargs: see the parent class.

    References:
        [1] Online Graph Pruning for Pathfinding On Grid Maps

    Examples:
        >>> map_ = Grid(bounds=[[0, 15], [0, 15]])
        >>> planner = JPS(map_=map_, start=(5, 5), goal=(10, 10))
        >>> path, path_info = planner.plan()
        >>> print(path_info['success'])
        True
        
        >>> planner.map_.type_map[3:10, 6] = TYPES.OBSTACLE
        >>> path, path_info = planner.plan()
        >>> print(path_info['success'])
        True

        >>> planner.map_.strict_collision = False
        >>> abs(planner.plan()[1]['length'] - AStar(map_=map_, start=(5, 5), goal=(10, 10)).plan()[1]['length']) < 1e-6
        True

        >>> map_ = Grid(bounds=[[0, 11], [0, 11], [0, 11]])
        >>> map_.type_map[5, :8, :8] = TYPES.OBSTACLE
        >>> jps, a_star = [cls(map_=map_, start=(2, 1, 6), goal=(8, 2, 5)).plan()[1]['length'] for cls in (JPS, AStar)]
        >>> abs(jps - a_star) < 1e-6
        True

        >>> planner = JPS(map_=Grid(bounds=[[0, 1500], [0, 3]]), start=(1, 1), goal=(1400, 1))
        >>> print(planner.plan()[1]['success'])
        True
    """
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Precompute all possible movement directions for N-dimensional grid
        self.directions = self.map_._diagonal_offsets if self.diagonal else self.map_._orthogonal_offsets

    def __str__(self) -> str:
        return "JPS"

    def plan(self) -> Union[List[Tuple[float, ...]], Dict[str, Any]]:
        """
        Interface for planning using Jump Point Search.

        Returns:
            path: A list containing the path waypoints
            path_info: A dictionary containing the path information
        """
        # OPEN list (priority queue) and CLOSED list (hash table)
        OPEN = []
        start_node = Node(self.start, None, 0, self.get_heuristic(self.start))
        heapq.heappush(OPEN, start_node)
        CLOSED = dict()

        # Jumps that are already known in this search, for each direction and point
        known_jumps = self._init_known_jumps()

        while OPEN:
            node = heapq.heappop(OPEN)

            # Skip if node is already processed
            if node.current in CLOSED:
                continue

            # Goal found
            if node.current == self.goal:
                CLOSED[node.current] = node
                path, length, cost = self.extract_path(CLOSED)
                return path, {
                    "success": True, 
                    "start": self.start, 
                    "goal": self.goal, 
                    "length": length, 
                    "cost": cost, 
                    "expand": CLOSED
                }

            # Find all jump points from current node
            jump_points = []
            for direction in self.directions:
                jp = self.jump(node, direction, known_jumps)
                if jp and jp.current not in CLOSED:
                    jp.parent = node.current
                    jp.g = node.g + self.get_cost(node.current, jp.current)
                    jp.h = self.get_heuristic(jp.current)
                    jump_points.append(jp)

            # Add jump points to OPEN list
            for jp in jump_points:
                heapq.heappush(OPEN, jp)
                
                # Check if we found the goal
                if jp.current == self.goal:
                    # Push goal node and break
                    heapq.heappush(OPEN, jp)
                    break

            # Add current node to CLOSED list
            CLOSED[node.current] = node

        # If no path found
        return self._set_failure_result(CLOSED)

    def _init_known_jumps(self) -> np.ndarray:
        """
        Get an empty table of known jumps. It is valid as long as the map and the goal stay the same.

        Returns:
            known_jumps: For each direction and point reached in it, 0 if unknown, -1 if there is
                no jump point, otherwise the number of steps to the jump point plus one
        """
        return np.zeros((3 ** self.dim, int(np.prod(self.map_.shape))), dtype=np.int32)

    def jump(self, node: Node, direction: Node, known_jumps: np.ndarray = None) -> Union[Node, None]:
        """
        Search for a jump point in a given direction.

        Args:
            node: Current node to start the jump from
            direction: Direction of the jump (as a Node with integer coordinates)
            known_jumps: Table of known jumps, filled by this method (default: start with an empty one)

        Returns:
            jump_point: The found jump point or None if no jump point exists
        """
        if known_jumps is None:
            known_jumps = self._init_known_jumps()

        steps = _jps_jump(
            np.asarray(node.current, dtype=np.int64),
            np.asarray(direction.current, dtype=np.int64),
            np.asarray(self.goal, dtype=np.int64),
            self.map_._diagonal_offsets_array,
            known_jumps,
            self.map_._shape_array,
            self.map_._type_map_flat(),
            self.map_._esdf_flat(),
            TYPES.OBSTACLE,
            TYPES.INFLATION,
            self.map_.strict_collision or not self.diagonal,
        )
        if steps <= 0:
            return None

        return Node(tuple(n + steps * d for n, d in zip(node.current, direction.current)), node.current, 0, 0)
