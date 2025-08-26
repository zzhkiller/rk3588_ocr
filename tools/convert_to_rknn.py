from rknn.api import RKNN

def export_rknn(onnx_path, rknn_path):
    rknn = RKNN()
    print("--> Config model")
    rknn.config(target_platform='rk3588')

    print("--> Load onnx model")
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print("Load failed")
        exit(ret)

    print("--> Build rknn model")
    ret = rknn.build(do_quantization=True, dataset='./tools/dataset.txt')
    if ret != 0:
        print("Build failed")
        exit(ret)

    print("--> Export rknn model")
    rknn.export_rknn(rknn_path)
    rknn.release()

if __name__ == '__main__':
    export_rknn('./models/det.onnx', './models/det.rknn')
    export_rknn('./models/rec.onnx', './models/rec.rknn')
