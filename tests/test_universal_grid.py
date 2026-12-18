"""Tests for the RGB332 field and food-world interaction adapter."""
import unittest

from static_agent_training.experimental.universal_grid import Body, FoodGrid, Scene, gradient_terrain


class UniversalGridTests(unittest.TestCase):
    def test_opacity_changes_visibility_independently_of_solidity(self):
        behind = Body((26,), 78)
        for solid in (False, True):
            transparent = Scene((Body((25,), 129, solid=solid), behind))
            opaque = Scene((Body((25,), 129, opaque=True, solid=solid), behind))
            self.assertEqual(transparent.measurement(24)[13:15], bytes((129, 78)))
            self.assertEqual(opaque.measurement(24)[13:15], bytes((129, 0)))

    def test_rgb332_width_and_translation_aliases(self):
        scene = Scene()
        self.assertEqual(scene.measurement(0), bytes(25))
        self.assertEqual(scene.position_targets()[bytes(25)], tuple(range(49)))
        scene.add(Body((24, 25), 255))
        self.assertEqual(scene.measurement(24)[12:14], b'\xff\xff')

    def test_gradient_views_are_unique_and_ground_is_restored(self):
        scene = Scene(ground=gradient_terrain())
        self.assertEqual(len(scene.position_targets()), 49)
        views = [scene.measurement(cell) for cell in (24,25,31)]
        self.assertEqual(views[1][12]-views[0][12], 32)
        self.assertEqual(views[2][12]-views[0][12], 4)
        body = Body((24,), 255)
        scene.add(body)
        self.assertEqual(scene.measurement(24)[12], 255)
        scene.remove(body)
        self.assertEqual(scene.measurement(24), views[0])

    def test_last_affordable_move_can_eat_and_later_idle_costs_one(self):
        world = FoodGrid(1, initial_energy=1)
        world.position = 24
        world.scene = Scene((Body((25,), 28, nutrition=8),))
        right = next(wire for wire, code in world.actions.items() if code == 7)
        observation = world.step((right,))
        self.assertEqual((world.position, world.energy, world.food_eaten), (25, 8, 1))
        self.assertTrue(world.goal_reached(observation))
        self.assertEqual(len(world.scene.cells), 1)
        world.step((None,))
        self.assertEqual(world.energy, 7)


if __name__ == '__main__':
    unittest.main()
