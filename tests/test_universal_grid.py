"""Tests for the RGB332 field and food-world interaction adapter."""
import unittest

from static_agent_training.experimental.universal_grid import Body, FoodGrid, Scene, banded_gradient_terrain, gradient_terrain, rgb444_gradient, rgb444_measurement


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

    def test_banded_gradient_has_fixed_colour_transitions(self):
        terrain = banded_gradient_terrain()
        scene = Scene(ground=terrain)
        self.assertEqual(len(scene.position_targets()), 49)
        for y in range(7):
            for x in range(7):
                cell = y * 7 + x
                colour = terrain[cell]
                self.assertEqual(scene.measurement(cell)[12], colour)
                if x < 6:
                    self.assertEqual(terrain[cell + 1] >> 2, (colour >> 2) + 8)
                    self.assertEqual(terrain[cell + 1] & 3, (colour + 1) & 3)
                if y < 6:
                    self.assertEqual(terrain[cell + 7] >> 2, (colour >> 2) + 1)
                    self.assertEqual(terrain[cell + 7] & 3, (colour + 1) & 3)

    def test_rgb444_distance_attenuation(self):
        white = (0xfff,) * 100
        view = rgb444_measurement(white, 10, 5, 55)
        self.assertEqual((view[12], view[13], view[14]), (0xfff, 0x888, 0x555))
        self.assertEqual(rgb444_measurement(white, 10, 5, 0)[0], 0)
        self.assertEqual(len(set(rgb444_gradient(10))), 100)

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
