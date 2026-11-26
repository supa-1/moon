import json
import struct
import unittest
from urllib.request import urlopen
import cv2
import numpy as np
from mission.preview_web import PreviewWeb
from simple_cube_yolo import Viewer,encode_image


class UncompressedPreviewTests(unittest.TestCase):
    def image(self):
        return np.random.default_rng(20261116).integers(0,256,(1080,1920,3),dtype=np.uint8)

    def assert_bmp(self,data):
        self.assertEqual(data[:2],b'BM')
        self.assertEqual(struct.unpack_from('<ii',data,18),(1920,1080))
        self.assertEqual(struct.unpack_from('<H',data,28)[0],24)
        self.assertEqual(struct.unpack_from('<I',data,30)[0],0)  # BI_RGB: uncompressed pixels.

    def test_standalone_default_bitmap_has_no_pixel_loss(self):
        image=self.image();data=encode_image(image)
        self.assert_bmp(data)
        restored=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(restored,image)

    def test_integrated_bitmap_endpoint_keeps_native_dimensions(self):
        image=self.image();original=image.copy()
        view=PreviewWeb(dict(host='127.0.0.1',port=0,fps=5,jpeg_quality=95,image_format='bmp')).start()
        base='http://127.0.0.1:%s'%view.server.server_address[1]
        try:
            status=dict(phase='PREVIEW_ONLY',reason='depth_batch_collecting',hit_count=0,required_samples=25,
                        camera_image_size=[1920,1080])
            view.publish(image,[],status)
            snapshot=json.load(urlopen(base+'/status.json'))
            self.assertEqual(snapshot['frame_url'],'/frame.bmp');self.assertEqual(snapshot['preview_format'],'bmp')
            response=urlopen(base+snapshot['frame_url']);self.assertEqual(response.headers['Content-Type'],'image/bmp')
            data=response.read();self.assert_bmp(data)
            restored=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(restored[500:700,500:700],image[500:700,500:700])
            np.testing.assert_array_equal(image,original)
        finally:view.close()

    def test_standalone_uses_pollable_bitmap_without_jpeg_stream(self):
        image=self.image();view=Viewer(0,dict(image_size=[1920,1080]))
        base='http://127.0.0.1:%s'%view.server.server_address[1]
        try:
            view.publish(encode_image(image),{'frames':1})
            status=json.load(urlopen(base+'/status'))
            self.assertEqual(status['preview_format'],'bmp');self.assertTrue(status['has_image'])
            response=urlopen(base+status['frame_url'])
            self.assertEqual(response.headers['Content-Type'],'image/bmp')
            data=response.read();self.assert_bmp(data)
            np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR),image)
        finally:view.close()


if __name__=='__main__':unittest.main()
