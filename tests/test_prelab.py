import csv
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch, Mock

import httpx
import numpy as np
from PIL import Image
from piper_control import piper_interface as sdk

from piper_llm.arm import Arm
from piper_llm.deciders import Astra, Decision, parse_choice, parse_response
from piper_llm.diagnostics import decode, FEEDBACK, FIXED, WRIST
from piper_llm.lab import assess, calibrate, capture, deproject, HEADER, locate, reach, snapshot
from piper_llm.piperx import PiperX
from piper_llm.rua import Observations, SimArm, MockAstra, episode, resume_events

BOXES = [dict(label=k, score=.6, xyxy=box) for k, box in zip(
    ["red","yellow","blue","tray"],
    [[70,25,110,105],[160,25,210,110],[270,35,320,110],[130,165,300,290]])]


class Responses(unittest.TestCase):
    def setUp(self):
        self.tool = dict(type="function_call", name="select_skill",
                         arguments=json.dumps(dict(target="yellow", layout="RYB", skill="lift", note="test")))
        self.response = dict(status="completed",output=[{"type":"message","content":[]},self.tool])

    def test_stream_with_commentary(self):
        event = json.dumps(dict(type="response.completed",response=self.response))
        result = parse_response(httpx.Response(200,text="event: response.completed\ndata: "+event+"\n\n"))
        self.assertEqual(parse_choice(result,{"lift":""},True)["skill"],"lift")

    def test_partial_failed_and_bad_json(self):
        for text in ["", "data: {}", 'data: {"type":"response.failed"}', "{bad", '{"status":"incomplete"}']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_response(httpx.Response(200,text=text))
        with self.assertRaises(RuntimeError):
            parse_response(httpx.Response(502,text="upstream"))

    def test_invalid_skill_tool_or_duplicate(self):
        for items in [[self.tool,self.tool],[dict(self.tool,name="raw")],[self.tool],
                      [dict(self.tool,arguments="null")],
                      [dict(type="message",content=[dict(type="refusal")]),self.tool]]:
            with self.assertRaises(ValueError):
                parse_choice(dict(output=items),{"done":""},True)

    @patch.dict(os.environ,clear=True)
    def test_timeout_and_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp)/".env"
            cfg.write_text('ASTRA_BASE_URL=https://mock.invalid/v1\nASTRA_API_KEY=secret-value\n'
                           'ASTRA_MODEL=["a","b"]\nASTRA_MODEL_INDEX=1\nASTRA_TIMEOUT=2\n')
            a = Astra.from_env(cfg)
            self.assertNotIn("secret-value",repr(a))
            self.assertEqual(a.model,"b")
            with patch("httpx.post",side_effect=httpx.ReadTimeout("test")) as request:
                with self.assertRaisesRegex(RuntimeError,"timeout"):
                    a.choose({},{"lift":""},"test",{"img":np.zeros((4,4,3),np.uint8)})
                self.assertEqual(request.call_count,1)
                self.assertEqual(request.call_args.args,("https://mock.invalid/v1/responses",))
                self.assertEqual(request.call_args.kwargs["timeout"],2)
                self.assertEqual(a.history,[])


class Simulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = PiperX(.12)

    def test_missing_duplicate_and_placed(self):
        for boxes in (BOXES[1:], BOXES[:-1], BOXES+[BOXES[0]]):
            with self.assertRaises(ValueError):
                Observations(boxes)
        placed = [dict(BOXES[0],xyxy=[140,190,180,240])]+BOXES[1:]
        with self.assertRaisesRegex(ValueError,"inside tray"):
            episode(self.kin,placed,None,"red",MockAstra(),[])

    def test_bad_decisions(self):
        mock = MockAstra()
        for target, skill in [("red","approach_target"),("blue","open_gripper"),("blue","not_a_skill")]:
            mock.choose = Mock(return_value=Decision(skill,raw=dict(target=target,layout="RYB")))
            with self.assertRaises(ValueError), patch.object(SimArm,"execute") as execute:
                episode(self.kin,BOXES,None,"blue",mock,[])
            execute.assert_not_called()

    def test_mock_and_replay_guard(self):
        events = []
        with patch("httpx.post",side_effect=AssertionError), patch("socket.socket",side_effect=AssertionError):
            episode(self.kin,BOXES,None,"yellow",MockAstra(),events)
        self.assertEqual(len(events),9)
        self.assertEqual(events[-1]["skill"],"done")
        self.assertTrue(events[-1]["state"]["task_complete"])
        self.assertTrue(events[2]["feedback"]["simulated_held"])
        with self.assertRaisesRegex(ValueError,"state mismatch"):
            episode(self.kin,BOXES,None,"yellow",Astra(),[],[dict(events[0],state={})])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"prior"
            p.write_text('{"image":"test","image_sha256":"old"}')
            with self.assertRaisesRegex(ValueError,"image_sha256"):
                resume_events(p,dict(image="test",image_sha256="changed"))

    def test_impossible_and_nonfinite(self):
        arm = SimArm(self.kin)
        for xyz in ([np.nan,0,0],[2,0,2]):
            with self.assertRaises(ValueError):
                self.kin.checked_ik(xyz,0,arm.q)

    def test_sdk_units_on_stub_only(self):
        # Exercise wrapper conversion without constructing or connecting to a CAN interface.
        stub = Mock(_piper_arm_type=sdk.PiperArmType.PIPER_X, _piper_gripper_type=sdk.PiperGripperType.V2)
        q = SimArm(self.kin).q
        sdk.PiperInterface.command_joint_positions(stub,q,raw=True)
        sdk.PiperInterface.command_gripper(stub,.042)
        self.assertTrue(np.allclose(np.deg2rad(np.array(stub.piper.JointCtrl.call_args.args)/1000),q,atol=1e-5))
        self.assertEqual(stub.piper.GripperCtrl.call_args.args[0],42000)

    @patch.dict(os.environ,clear=True)
    def test_original_entry_blocked(self):
        with patch.object(sdk,"PiperInterface",side_effect=AssertionError), self.assertRaises(RuntimeError):
            Arm()

    def test_can_status_and_units(self):
        packets = {key:bytes(8) for key in FEEDBACK}
        packets[0x2A6] = struct.pack(">ii",-90000,0)
        packets[0x2A8] = struct.pack(">ii",42000,0)
        state = decode(packets)
        self.assertAlmostEqual(state["joints_rad"][2],-np.pi/2)
        self.assertEqual(state["opening_m"],.042)
        for key,payload in [(0x2A6,struct.pack(">ii",915,0)),(0x2A8,b""),
                            (0x2A1,b"\0"*7+b"\1")]:
            with self.assertRaises(ValueError):
                decode({**packets,key:payload})


class Calibration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.meta = dict(serial=FIXED,width=640,height=480,cx=320,cy=240,fx=1000,fy=1000,
                         scale=.001,coeffs=[0.]*5,distortion="none",aligned_to="color")
        (self.path/"camera.json").write_text(json.dumps(self.meta))
        Image.new("RGB",(640,480)).save(self.path/"rgb.png")
        self.depth = np.full((480,640),.8,np.float32)
        np.save(self.path/"depth_m.npy",self.depth)
        self.rows = []
        for x,y in [(100,90),(310,90),(480,90),(100,310),(310,310),(480,310),(160,180),(410,220)]:
            role = "fit" if len(self.rows)<6 else "check"
            self.rows.append([role,x,y,205-.8*(y-240),-80-.8*(x-320),0])
        self.save()

    def save(self):
        with (self.path/"points.csv").open("w") as f:
            csv.writer(f).writerows([HEADER]+self.rows)

    def test_calibration_to_reach(self):
        path = calibrate(self.path)
        self.assertTrue(np.allclose(json.loads(path.read_text())["translation"],[.205,-.08,.8]))
        cfg = dict(tcp_m=.12,pick_z_m=.06,carry_z_m=.145,release_z_m=.085,yaw_rad=np.pi/2,
                   seed_rad=[0,1.53,-1.31,1.44,0,0])
        profile = self.path/"profile.json"
        profile.write_text(json.dumps(cfg))
        hits = list(Observations(BOXES).hits.values())
        hits[-1].phrase = "green tray"
        with patch("piper_llm.perception.Detector") as det, patch(
                "piper_llm.perception.carton_colour",side_effect=["red","yellow","blue"]),patch("builtins.print"):
            for h in hits[:-1]:
                h.phrase = "milk carton"
            det.return_value.detect.return_value = hits
            locate(self.path,path)
            result = reach(self.path,profile)
            with patch("piper_llm.deciders.Astra.from_env") as factory:
                client = factory.return_value
                client.model, client.seconds, client.usage = "test", 1., {}
                client.choose.return_value = Decision("approach_target",raw=dict(layout="RYB",target="yellow"))
                assess(self.path,"yellow")
                with self.assertRaises(ValueError):
                    assess(self.path,"blue")
        self.assertEqual(sum(map(len,result.values())),18)

    def test_holdout_and_degenerate(self):
        self.rows[-1][-1] = 20
        self.save()
        with self.assertRaisesRegex(ValueError,"Residual"):
            calibrate(self.path)
        self.rows[1] = self.rows[0]
        self.save()
        with self.assertRaisesRegex(ValueError,"duplicate"):
            calibrate(self.path)
        self.assertFalse(list(self.path.glob("calibration*.json")))

    def test_invalid_depth_and_camera(self):
        self.depth.fill(0)
        with self.assertRaises(ValueError):
            deproject(self.meta,self.depth,300,200)
        (self.path/"camera.json").write_text(json.dumps(dict(self.meta,serial=WRIST)))
        with self.assertRaises(ValueError):
            snapshot(self.path)

    def test_capture_and_video_stub(self):
        import cv2
        import pyrealsense2 as rs
        intr = rs.intrinsics()
        intr.width, intr.height = 640,480
        intr.model = rs.distortion.none
        intr.fx, intr.fy = 1000,1000
        with patch("piper_llm.lab.RealSense") as camera, patch(
                "piper_llm.lab.Path",return_value=self.path/"video"), patch(
                "piper_llm.lab.time.monotonic",side_effect=[0,.1,.2,1.1]):
            cam = camera.return_value
            cam.intrinsics, cam.serial, cam.scale = intr,FIXED,.001
            cam.fx,cam.fy,cam.cx,cam.cy = 1000,1000,320,240
            cam.frames.return_value = (np.zeros((480,640,3),np.uint8),self.depth)
            capture(1)
            cam.close.assert_called_once()
        stream = cv2.VideoCapture(str(self.path/"video/fixed.mp4"))
        try:
            self.assertTrue(stream.read()[0])
        finally:
            stream.release()


class FieldTrials(unittest.TestCase):
    def test_no_simulation_counted(self):
        from piper_llm.trials import prepare,summarize
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"field.csv"
            prepare(path)
            with self.assertRaises(FileExistsError):
                prepare(path)
            self.assertEqual(summarize(path)["pending"],18)
            path.write_text(path.read_text().replace("RYB,red,,,,,,","RYB,red,1,1,0,,,miss"))
            self.assertEqual(summarize(path)["completed"],1)
            self.assertEqual(summarize(path)["placed"],0)

    def test_resume(self):
        kin = PiperX(.12)
        prior, result = [], []
        episode(kin,BOXES,None,"yellow",MockAstra(),prior)
        for e in prior:
            e["decision"]["skill"] = e["skill"]
        with patch("httpx.post",side_effect=AssertionError):
            agent = Astra()
            agent.choose = Mock(return_value=Decision("done",raw=dict(target="yellow",layout="RYB")))
            episode(kin,BOXES,None,"yellow",agent,result,prior[:8])
            agent.choose.assert_called_once()
        self.assertEqual([e["replayed"] for e in result], [True]*8+[False])
