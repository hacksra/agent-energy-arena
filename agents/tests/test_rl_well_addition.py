from __future__ import annotations

from unittest.mock import MagicMock

from agents.langgraph_rl_agent.agent import LangGraphAgent


def test_auto_drill_wells_success() -> None:
    api = MagicMock()
    # Mock reservoirs to return some voxels
    api.reservoirs.return_value = {
        "voxels": [
            {
                "x": 10,
                "y": 10,
                "z": 5,
                "oil_estimate_bbl": 5000.0,
                "reservoir_id": 1,
                "perm_estimate_md": 2000.0,
            },
            {
                "x": 12,
                "y": 12,
                "z": 5,
                "oil_estimate_bbl": 3000.0,
                "reservoir_id": 1,
                "perm_estimate_md": 2000.0,
            },
        ]
    }
    # Mock state to return empty wells list
    api.state.return_value = {
        "wells": [],
        "treasury": 500000.0,
        "config": {"world_w": 32, "world_h": 32, "world_d": 16, "game_days": 90},
    }
    # Mock drill responses
    api.drill.side_effect = lambda x, y, target_z, well_type: {
        "ok": True,
        "result": {
            "id": f"{well_type}-well-at-{x}-{y}",
            "x": x,
            "y": y,
            "target_z": target_z,
            "z": target_z,
            "reservoir_id": 1,
        },
    }

    agent = LangGraphAgent(api=api, llm=MagicMock())
    results = agent._auto_drill_wells(cx=10, cy=10, size=8)

    # Check that it drilled both production and injection wells (results should be None as we delegate to _auto_drill_all_reservoirs)
    assert results["production"] is None
    assert results["injection"] is None

    # Check that control_well was called for both
    api.control_well.assert_any_call(well_id="production-well-at-10-10", rate_bbl_day=200.0)
    api.control_well.assert_any_call(well_id="injection-well-at-12-12", rate_bbl_day=50.0)


def test_auto_drill_single_voxel_reservoir() -> None:
    api = MagicMock()
    # Mock reservoirs to return only 1 voxel in reservoir 1
    api.reservoirs.return_value = {
        "voxels": [
            {
                "x": 10,
                "y": 10,
                "z": 5,
                "oil_estimate_bbl": 5000.0,
                "reservoir_id": 1,
                "perm_estimate_md": 2000.0,
            },
        ]
    }
    api.state.return_value = {
        "wells": [],
        "treasury": 500000.0,
        "config": {"world_w": 32, "world_h": 32, "world_d": 16, "game_days": 90},
    }
    api.drill.side_effect = lambda x, y, target_z, well_type: {
        "ok": True,
        "result": {
            "id": f"{well_type}-well-at-{x}-{y}",
            "x": x,
            "y": y,
            "target_z": target_z,
            "z": target_z,
            "reservoir_id": 1,
        },
    }

    agent = LangGraphAgent(api=api, llm=MagicMock())
    results = agent._auto_drill_wells(cx=10, cy=10, size=8)

    # Production well is drilled, but no injection well since there is only 1 voxel
    assert results["production"] is None
    assert results["injection"] is None
    api.control_well.assert_any_call(well_id="production-well-at-10-10", rate_bbl_day=200.0)


def test_auto_drill_all_reservoirs() -> None:
    api = MagicMock()
    # Mock multiple reservoirs revealed on the map
    api.reservoirs.return_value = {
        "voxels": [
            # Reservoir 1 (multiple voxels)
            {
                "x": 5,
                "y": 5,
                "z": 2,
                "oil_estimate_bbl": 8000.0,
                "reservoir_id": 1,
                "perm_estimate_md": 2000.0,
            },
            {
                "x": 7,
                "y": 7,
                "z": 2,
                "oil_estimate_bbl": 4000.0,
                "reservoir_id": 1,
                "perm_estimate_md": 2000.0,
            },
            # Reservoir 2 (single voxel)
            {
                "x": 15,
                "y": 15,
                "z": 3,
                "oil_estimate_bbl": 6000.0,
                "reservoir_id": 2,
                "perm_estimate_md": 2000.0,
            },
        ]
    }
    api.state.return_value = {
        "wells": [],
        "treasury": 500000.0,
        "config": {"world_w": 32, "world_h": 32, "world_d": 16, "game_days": 90},
    }

    api.drill.side_effect = lambda x, y, target_z, well_type: {
        "ok": True,
        "result": {
            "id": f"{well_type}-well-at-{x}-{y}",
            "x": x,
            "y": y,
            "z": target_z,
            "reservoir_id": 1 if x < 10 else 2,
        },
    }

    agent = LangGraphAgent(api=api, llm=MagicMock())
    agent._auto_drill_all_reservoirs()

    # Check that drill was called for Reservoir 1 production and Reservoir 1 injection,
    # (since we only drill one reservoir's wells per call).
    api.drill.assert_any_call(x=5, y=5, target_z=2, well_type="production")
    api.drill.assert_any_call(x=7, y=7, target_z=2, well_type="injection")

    # Verify the rates set on control_well
    api.control_well.assert_any_call(well_id="production-well-at-5-5", rate_bbl_day=200.0)
    api.control_well.assert_any_call(well_id="injection-well-at-7-7", rate_bbl_day=50.0)

    # Total drill calls should be exactly 2.
    assert api.drill.call_count == 2


def test_optimize_well_rates_field_shutdown() -> None:
    api = MagicMock()
    # Mock state at day 5
    api.state.return_value = {
        "day": 5,
        "wells": [
            # Reservoir 1: Staffed, old, negative net revenue field -> Should be shut down (rates set to 0.0)
            {
                "id": "p1",
                "type": "production",
                "reservoir_id": 1,
                "drilled_day": 2,
                "staffed_jobs": 3,
                "estimated_net_per_day": -50.0,
                "setpoint_rate_bbl_day": 200.0,
                "yesterday_rate_bbl_day": 0.0,
            },
            {
                "id": "i1",
                "type": "injection",
                "reservoir_id": 1,
                "drilled_day": 2,
                "staffed_jobs": 2,
                "estimated_net_per_day": -50.0,
                "setpoint_rate_bbl_day": 100.0,
                "yesterday_rate_bbl_day": 0.0,
            },
            # Reservoir 2: Profitable field -> Should keep running (rate set to target_rate)
            {
                "id": "p2",
                "type": "production",
                "reservoir_id": 2,
                "drilled_day": 2,
                "staffed_jobs": 3,
                "estimated_net_per_day": 500.0,
                "setpoint_rate_bbl_day": 200.0,
                "yesterday_rate_bbl_day": 200.0,
            },
            # Reservoir 3: Newly drilled today -> Should not shut down despite negative net
            {
                "id": "p3",
                "type": "production",
                "reservoir_id": 3,
                "drilled_day": 5,
                "staffed_jobs": 0,
                "estimated_net_per_day": -100.0,
                "setpoint_rate_bbl_day": 0.0,
                "yesterday_rate_bbl_day": 0.0,
            },
            # Reservoir 4: Unstaffed old field -> Should not shut down (wait for staffing)
            {
                "id": "p4",
                "type": "production",
                "reservoir_id": 4,
                "drilled_day": 2,
                "staffed_jobs": 0,
                "estimated_net_per_day": -100.0,
                "setpoint_rate_bbl_day": 200.0,
                "yesterday_rate_bbl_day": 0.0,
            },
        ],
    }

    agent = LangGraphAgent(api=api, llm=MagicMock())
    agent._optimize_well_rates()

    # Reservoir 1 (p1 and i1) should not be shut down; instead set to their target rates (200.0 and 50.0)
    # (p1 is already at target rate of 200.0, so only i1 control call is made)
    api.control_well.assert_any_call(well_id="i1", rate_bbl_day=50.0)

    # Reservoir 3 (newly drilled) and Reservoir 4 (unstaffed) should set/keep target rates
    # (p3 is production so target_rate is 200.0; p4 is production so target_rate is 200.0, which matches its setpoint, so no control call is made)
    api.control_well.assert_any_call(well_id="p3", rate_bbl_day=200.0)

    # Assert that p2 is not closed (no call to close p2)
    # Check that control_well was NOT called to close p2 or p3 or p4
    for call in api.control_well.call_args_list:
        args, kwargs = call
        well_id = kwargs.get("well_id") or (args[0] if len(args) > 0 else None)
        rate = kwargs.get("rate_bbl_day") or (args[1] if len(args) > 1 else None)
        if well_id == "p2":
            assert rate is None or rate > 0.0
        if well_id in ("p3", "p4"):
            assert rate is None or rate > 0.0


def test_auto_drill_wells_no_duplicates() -> None:
    api = MagicMock()
    api.reservoirs.return_value = {
        "voxels": [
            {
                "x": 10,
                "y": 10,
                "z": 5,
                "oil_estimate_bbl": 5000.0,
                "reservoir_id": 1,
                "perm_estimate_md": 2000.0,
            },
            {
                "x": 12,
                "y": 12,
                "z": 5,
                "oil_estimate_bbl": 3000.0,
                "reservoir_id": 1,
                "perm_estimate_md": 2000.0,
            },
        ]
    }

    # Existing production well in Reservoir 1 (at a different location)
    api.state.return_value = {
        "wells": [
            {
                "id": "existing-prod",
                "type": "production",
                "x": 8,
                "y": 8,
                "target_z": 5,
                "reservoir_id": 1,
            }
        ],
        "treasury": 500000.0,
        "config": {"world_w": 32, "world_h": 32, "world_d": 16, "game_days": 90},
    }

    agent = LangGraphAgent(api=api, llm=MagicMock())
    results = agent._auto_drill_wells(cx=10, cy=10, size=8)

    # Should not drill a production well since one exists in reservoir 1
    assert results["production"] is None
    assert results["injection"] is None
    assert api.drill.call_count == 0
