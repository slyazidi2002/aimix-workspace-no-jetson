package com.aimix.app;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Thin bridge between the Python "onnxruntime" shim (app/src/main/python/onnxruntime) and Microsoft's
 * onnxruntime-android library. Python passes raw little-endian tensor bytes + dtype + shape, and gets the
 * outputs back the same way, so no per-element conversion happens on either side.
 *
 * dtype strings follow numpy names: float32, float64, int64, int32, int8, uint8, bool.
 */
public final class OrtBridge {
    private static final OrtEnvironment ENV = OrtEnvironment.getEnvironment();

    private OrtBridge() {}

    public static OrtSession open(String path, int intraOpThreads, boolean fullOptimization) throws OrtException {
        return open(path, intraOpThreads, fullOptimization, false);
    }

    /** xnnpack: add ONNX Runtime's XNNPACK execution provider (optimized ARM kernels) before the CPU provider. */
    public static OrtSession open(String path, int intraOpThreads, boolean fullOptimization, boolean xnnpack)
            throws OrtException {
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        if (xnnpack) {
            Map<String, String> xo = new HashMap<>();
            xo.put("intra_op_num_threads", String.valueOf(Math.max(1, intraOpThreads)));
            opts.addXnnpack(xo);
            // XNNPACK has its own thread pool: the ORT CPU pool is then only for the ops XNNPACK doesn't take
            opts.setIntraOpNumThreads(1);
            opts.addConfigEntry("session.intra_op.allow_spinning", "0");
        } else if (intraOpThreads > 0) {
            opts.setIntraOpNumThreads(intraOpThreads);
        }
        opts.setOptimizationLevel(fullOptimization
                ? OrtSession.SessionOptions.OptLevel.ALL_OPT
                : OrtSession.SessionOptions.OptLevel.BASIC_OPT);
        // Memory, measured with the GA/EFW model (input 1x24x3x384x576): with ORT's default CPU arena and memory
        // patterns the process grows to ~1.4 GB after two sweeps and keeps it (the arena never shrinks), which made
        // Android's low-memory killer stop the app on a 2.7 GB Galaxy A21s. Without them: peak ~0.6 GB during a
        // run, back to ~0.2 GB between runs. Outputs are identical; runs are a little slower.
        opts.setCPUArenaAllocator(false);
        opts.setMemoryPatternOptimization(false);
        return ENV.createSession(path, opts);
    }

    /** Wraps raw tensor bytes in a tensor (one direct buffer). The caller closes it after run(). */
    public static OnnxTensor makeTensor(byte[] data, String dtype, long[] shape) throws OrtException {
        ByteBuffer buf = ByteBuffer.allocateDirect(data.length).order(ByteOrder.nativeOrder());
        buf.put(data);
        buf.rewind();
        return OnnxTensor.createTensor(ENV, buf, shape, javaType(dtype));
    }

    /** One entry per input (or output): "name\tonnx_type\tdim,dim,..." with -1 for symbolic dimensions. */
    public static String[] describe(OrtSession session, boolean outputs) throws OrtException {
        Map<String, NodeInfo> info = outputs ? session.getOutputInfo() : session.getInputInfo();
        List<String> rows = new ArrayList<>();
        for (NodeInfo n : info.values()) {
            String type = "unknown";
            StringBuilder dims = new StringBuilder();
            if (n.getInfo() instanceof TensorInfo) {
                TensorInfo t = (TensorInfo) n.getInfo();
                type = onnxTypeName(t.type);
                long[] shape = t.getShape();
                for (int i = 0; i < shape.length; i++) {
                    if (i > 0) dims.append(',');
                    dims.append(shape[i]);
                }
            }
            rows.add(n.getName() + "\t" + type + "\t" + dims);
        }
        return rows.toArray(new String[0]);
    }

    /**
     * Runs the session. Returns Object[]{ byte[][] data, String[] dtype, long[][] shape, String[] names },
     * one entry per requested output (all outputs, in model order, when outputNames is null).
     */
    public static Object[] run(OrtSession session, String[] inputNames, OnnxTensor[] inputs, String[] outputNames)
            throws OrtException {
        Map<String, OnnxTensor> feed = new HashMap<>();
        for (int i = 0; i < inputNames.length; i++) feed.put(inputNames[i], inputs[i]);
        {
            Set<String> wanted = outputNames == null
                    ? new LinkedHashSet<>(session.getOutputNames())
                    : new LinkedHashSet<>(java.util.Arrays.asList(outputNames));
            try (OrtSession.Result result = session.run(feed, wanted)) {
                int n = wanted.size();
                byte[][] data = new byte[n][];
                String[] dtypes = new String[n];
                long[][] shapes = new long[n][];
                String[] names = new String[n];
                int k = 0;
                for (String name : wanted) {
                    OnnxValue v = result.get(name).orElseThrow(() -> new IllegalStateException("missing output " + name));
                    if (!(v instanceof OnnxTensor)) throw new IllegalStateException("output " + name + " is not a tensor");
                    OnnxTensor t = (OnnxTensor) v;
                    TensorInfo ti = t.getInfo();
                    ByteBuffer bb = t.getByteBuffer();     // a copy of the tensor bytes, native order
                    byte[] bytes = new byte[bb.remaining()];
                    bb.get(bytes);
                    data[k] = bytes;
                    dtypes[k] = numpyName(ti.type);
                    shapes[k] = ti.getShape();
                    names[k] = name;
                    k++;
                }
                return new Object[]{data, dtypes, shapes, names};
            }
        }
    }

    private static OnnxJavaType javaType(String dtype) {
        switch (dtype) {
            case "float32": return OnnxJavaType.FLOAT;
            case "float64": return OnnxJavaType.DOUBLE;
            case "int64": return OnnxJavaType.INT64;
            case "int32": return OnnxJavaType.INT32;
            case "int8": return OnnxJavaType.INT8;
            case "uint8": return OnnxJavaType.UINT8;
            case "bool": return OnnxJavaType.BOOL;
            default: throw new IllegalArgumentException("unsupported input dtype " + dtype);
        }
    }

    private static String numpyName(OnnxJavaType t) {
        switch (t) {
            case FLOAT: return "float32";
            case DOUBLE: return "float64";
            case INT64: return "int64";
            case INT32: return "int32";
            case INT8: return "int8";
            case UINT8: return "uint8";
            case BOOL: return "bool";
            default: throw new IllegalArgumentException("unsupported output type " + t);
        }
    }

    private static String onnxTypeName(OnnxJavaType t) {
        switch (t) {
            case FLOAT: return "tensor(float)";
            case DOUBLE: return "tensor(double)";
            case INT64: return "tensor(int64)";
            case INT32: return "tensor(int32)";
            case INT8: return "tensor(int8)";
            case UINT8: return "tensor(uint8)";
            case BOOL: return "tensor(bool)";
            default: return "tensor(" + t.name().toLowerCase() + ")";
        }
    }
}
