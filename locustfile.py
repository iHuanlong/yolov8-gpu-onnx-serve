from locust import HttpUser, task, between
import os


TEST_IMAGE = "test.jpg"

if not os.path.exists(TEST_IMAGE):
    raise FileNotFoundError(f"测试图片 {TEST_IMAGE} 不存在，请放在项目根目录")


class YoloDetectUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task
    def detect(self):
        with open(TEST_IMAGE, "rb") as f:
            files = {"file": ("test.jpg", f, "image/jpeg")}
            with self.client.post(
                "/detect",
                files=files,
                catch_response=True,
            ) as response:
                if response.status_code != 200:
                    response.failure(f"HTTP {response.status_code}")
                else:
                    data = response.json()
                    if "detections" not in data:
                        response.failure("响应中无 detections 字段")
