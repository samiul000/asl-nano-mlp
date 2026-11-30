/* TinyMaix AVR model port for the ASL MLP (adapter code, not upstream).
 *
 * The vendored AVR example copies each whole layer body into a fixed 360 B RAM
 * buffer. The ASL FC0 body is 1664 B, so that path overflows. This port instead
 * keeps only the 64-byte model head and a 64-byte layer head in RAM and reads
 * weights / bias / scales straight from PROGMEM.
 *
 * It relies on the upstream runtime being linkable but overridable:
 *   - tm_load / tm_unload / tm_preprocess / tm_run are declared TM_WEAK upstream,
 *     so these strong definitions win.
 *   - Only TML_FC and TML_RESHAPE occur in this model, handled here.
 *
 * Extension: upstream tml_fc has no activation and ignores the FC body's spare
 * `reserve` word. Our tmdl stores the fused activation there (0 none, 1 relu);
 * tml_fc_progmem() reads it. See tinymaix_baseline/LIMITATIONS.md.
 */
#include "tinymaix.h"

#define LHEAD_MAX 64
static uint8_t bin_head[sizeof(tm_mdlbin_t)];
static uint8_t l_head[LHEAD_MAX];
static const uint8_t* l_bin;

static void read_progmem(void* dst, const uint8_t* src, uint16_t n) {
    uint8_t* d = (uint8_t*)dst;
    for (uint16_t i = 0; i < n; i++) d[i] = pgm_read_byte(src + i);
}

/* FC with weights/bias/scales in flash. Mirrors upstream tml_fc:
 *   sum = dot(x_q, w_q) + b_q          (b_q already carries the -in_zp fusion)
 *   real = sum * in_s * ws[0]
 *   [relu on the real value]
 *   out_q = real / out_s + out_zp      (C float->int truncation)
 */
static tm_err_t tml_fc_progmem(tm_mat_t* in, tm_mat_t* out,
                               const uint8_t* w, const uint8_t* b, const uint8_t* ws,
                               sctype_t in_s, sctype_t out_s, zptype_t out_zp, uint16_t act) {
    float wscale;
    memcpy_P(&wscale, ws, sizeof(float));
    mtype_t* data = in->data;
    int mi = in->c;
    for (int c = 0; c < out->c; c++) {
        int32_t sum = 0;
        const uint8_t* wp = w + (uint32_t)c * mi;
        for (int cc = 0; cc < mi; cc++)
            sum += (int32_t)data[cc] * (int32_t)(int8_t)pgm_read_byte(wp + cc);
        int32_t bc;
        memcpy_P(&bc, b + (uint32_t)c * 4, 4);
        sum += bc;
        float v = (float)sum * in_s * wscale;
        if (act == TM_ACT_RELU && v < 0.0f) v = 0.0f;
        int32_t qi = (int32_t)(v / out_s + out_zp);
        if (qi > 127) qi = 127;
        else if (qi < -128) qi = -128;
        out->data[c] = (mtype_t)qi;
    }
    return TM_OK;
}

tm_err_t tm_load(tm_mdl_t* mdl, const uint8_t* bin, uint8_t* buf, tm_cb_t cb, tm_mat_t* in) {
    l_bin = bin;
    read_progmem(bin_head, bin, sizeof(tm_mdlbin_t));
    tm_mdlbin_t* mb = (tm_mdlbin_t*)bin_head;
    if (bin_head[0] != 'M' || bin_head[1] != 'A' || bin_head[2] != 'I' || bin_head[3] != 'X')
        return TM_ERR_MAGIC;
    if (mb->mdl_type != TM_MDL_TYPE) return TM_ERR_MDLTYPE;
    if (buf == NULL) return TM_ERR_OOM;   // this port uses a caller-provided static buf
    mdl->b = mb;
    mdl->cb = (void*)cb;
    mdl->buf = buf;
    mdl->main_alloc = 0;
    mdl->subbuf = NULL;
    mdl->layer_i = 0;
    mdl->layer_body = (uint8_t*)(l_bin + sizeof(tm_mdlbin_t));
    /* in: dims are at bin offset 20 (4 x uint16) */
    for (int i = 0; i < 4; i++)
        ((uint16_t*)in)[i] = (uint16_t)pgm_read_byte(bin + 20 + i * 2) |
                             ((uint16_t)pgm_read_byte(bin + 20 + i * 2 + 1) << 8);
    in->data = (mtype_t*)mdl->buf;
    return TM_OK;
}

void tm_unload(tm_mdl_t* mdl) { (void)mdl; }

tm_err_t tm_preprocess(tm_mdl_t* mdl, tm_pp_t pp_type, tm_mat_t* in, tm_mat_t* out) {
    read_progmem(l_head, l_bin + sizeof(tm_mdlbin_t), sizeof(tml_head_t));
    tml_head_t* l0h = (tml_head_t*)l_head;
    sctype_t in_s = l0h->in_s;
    zptype_t in_zp = l0h->in_zp;
    int in_size = in->h * in->w * in->c;
    switch (pp_type) {
    case TMPP_FP2INT:
        for (int i = 0; i < in_size; i++) {
            float v = in->dataf[i] / in_s + in_zp;
            v += (v >= 0.0f) ? 0.5f : -0.5f;   // round-half-away, matches host
            int32_t q = (int32_t)v;
            if (q > 127) q = 127; else if (q < -128) q = -128;
            out->data[i] = (mtype_t)q;
        }
        break;
    default:
        out->data = in->data;
        break;
    }
    return TM_OK;
}

tm_err_t tm_run(tm_mdl_t* mdl, tm_mat_t* in, tm_mat_t* out) {
    tm_mat_t _in, _out;
    tm_err_t res = TM_OK;
    int out_idx = 0;
    memcpy((void*)&_in, (void*)in, sizeof(tm_mat_t));
    mdl->layer_body = (uint8_t*)(l_bin + sizeof(tm_mdlbin_t));
    for (mdl->layer_i = 0; mdl->layer_i < mdl->b->layer_cnt; mdl->layer_i++) {
        uint16_t lsize = pgm_read_word(mdl->layer_body + 4);  // h->size
        uint16_t n = (lsize > LHEAD_MAX) ? LHEAD_MAX : lsize;
        read_progmem(l_head, mdl->layer_body, n);
        tml_head_t* h = (tml_head_t*)l_head;

        if (mdl->layer_i > 0) {
            _in.data = (mtype_t*)(mdl->buf + h->in_oft);
            for (int i = 0; i < 4; i++) ((uint16_t*)&_in)[i] = h->in_dims[i];
        }
        _out.data = (mtype_t*)(mdl->buf + h->out_oft);
        for (int i = 0; i < 4; i++) ((uint16_t*)&_out)[i] = h->out_dims[i];

        switch (h->type) {
        case TML_FC: {
            tml_fc_t* f = (tml_fc_t*)l_head;
            const uint8_t* body = mdl->layer_body;
            res = tml_fc_progmem(&_in, &_out, body + f->w_oft, body + f->b_oft, body + f->ws_oft,
                                 h->in_s, h->out_s, h->out_zp, (uint16_t)f->reserve);
            break;
        }
        case TML_RESHAPE:
            break;
        default:
            res = TM_ERR_LAYERTYPE;
            break;
        }
        if (res != TM_OK) return res;
        if (mdl->cb) ((tm_cb_t)mdl->cb)(mdl, h);
        if (h->is_out) {
            for (int i = 0; i < 4; i++) ((uint16_t*)&out[out_idx])[i] = h->out_dims[i];
            if (mdl->b->out_deq == 0) {
                out[out_idx].data = (mtype_t*)(mdl->buf + h->out_oft);
            } else {
                int out_size = h->out_dims[1] * h->out_dims[2] * h->out_dims[3];
                float* outf = (float*)(mdl->buf + h->out_oft + ((out_size + 7) / 8 * 8));
                for (int i = 0; i < out_size; i++)
                    outf[i] = ((sumtype_t)((mtype_t*)(mdl->buf + h->out_oft))[i] - h->out_zp) * h->out_s;
                out[out_idx].dataf = outf;
            }
            out_idx += 1;
        }
        mdl->layer_body += lsize;
    }
    return TM_OK;
}
