"""MemorySystem 线程安全公开接口的回归测试。"""

from utils.memory_system import MemorySystem


def test_store_snapshot_is_detached():
    memory = MemorySystem(persistence_path=None)
    memory.append_grouped_entry("assessments", "P001", {"score": 80})

    snapshot = memory.get_store_snapshot("assessments", {})
    snapshot["P001"][0]["score"] = 0

    assert memory.get_store_snapshot("assessments")["P001"][0]["score"] == 80


def test_waiting_queue_updates_existing_record():
    memory = MemorySystem(persistence_path=None)
    memory.update_waiting_queue("C001", "waiting", "P001", metadata={"mode": "fast"})
    memory.update_waiting_queue("C001", "in_consultation", "P001")

    queue = memory.get_store_snapshot("waiting_queue", [])
    assert len(queue) == 1
    assert queue[0]["stage"] == "in_consultation"
    assert queue[0]["mode"] == "fast"


def test_consultation_context_is_detached():
    memory = MemorySystem(persistence_path=None)
    memory.save_consultation_context("C001", {"stage": "reception"})

    context = memory.get_consultation_context("C001")
    context["stage"] = "被调用方意外修改"

    assert memory.get_consultation_context("C001")["stage"] == "reception"


def test_registered_patient_survives_memory_system_restart(tmp_path):
    """模拟服务重启，确认正式患者已经真正写入磁盘。"""
    memory_path = tmp_path / "hospital_memory_web.json"
    first_instance = MemorySystem(persistence_path=str(memory_path))

    saved = first_instance.add_or_update_patient_info(
        "PAT-PERSIST",
        {"registered": True, "name": "持久化测试患者"},
    )

    assert saved is True
    second_instance = MemorySystem(persistence_path=str(memory_path))
    assert second_instance.patient_exists("PAT-PERSIST", registered_only=True)
    assert second_instance.get_patient_info("PAT-PERSIST")["name"] == "持久化测试患者"


def test_delete_patient_removes_related_data(tmp_path):
    """删除档案时应一并清理患者关联资料，并持久化删除结果。"""
    memory_path = tmp_path / "hospital_memory_web.json"
    memory = MemorySystem(persistence_path=str(memory_path))
    memory.add_or_update_patient_info("PAT-DELETE", {"registered": True, "name": "待删除患者"})
    memory.add_patient_memory("PAT-DELETE", "comprehensive_report", {"title": "报告"})
    memory.save_vital_reading("PAT-DELETE", {"heart_rate": 70})
    memory.update_waiting_queue("CONSULT-1", "waiting", "PAT-DELETE")

    assert memory.delete_patient("PAT-DELETE") is True

    reloaded = MemorySystem(persistence_path=str(memory_path))
    assert not reloaded.patient_exists("PAT-DELETE")
    assert reloaded.get_vital_readings("PAT-DELETE") == []
    assert reloaded.get_store_snapshot("waiting_queue", []) == []


def test_delete_single_patient_material(tmp_path):
    """删除单份资料不能影响同一患者的其他报告。"""
    memory = MemorySystem(persistence_path=str(tmp_path / "hospital_memory_web.json"))
    memory.add_or_update_patient_info("PAT-REPORT", {"registered": True, "name": "报告患者"})
    memory.add_patient_memory("PAT-REPORT", "comprehensive_report", {"title": "报告一"})
    memory.add_patient_memory("PAT-REPORT", "periodic_assessment", {"title": "报告二"})
    materials = memory.get_patient_memory("PAT-REPORT", time_window="all")

    assert memory.delete_patient_memory("PAT-REPORT", materials[0]["memory_id"]) is True
    remaining = memory.get_patient_memory("PAT-REPORT", time_window="all")
    assert len(remaining) == 1
    assert remaining[0]["data"]["title"] == "报告二"
