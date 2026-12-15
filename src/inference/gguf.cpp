#include "blud/inference/gguf.hpp"
#include "quant_tables.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <limits>
#include <set>
#include <type_traits>
#include <thread>

namespace blud::inference {

struct GgufFile::Mapping {
#if defined(_WIN32)
 HANDLE file{INVALID_HANDLE_VALUE};
 HANDLE mapping{nullptr};
 void* view{nullptr};
 ~Mapping() {
  if(view) UnmapViewOfFile(view);
  if(mapping) CloseHandle(mapping);
  if(file!=INVALID_HANDLE_VALUE) CloseHandle(file);
 }
#else
 int fd{-1};
 void* view{MAP_FAILED};
 std::size_t size{0};
 ~Mapping() {
  if(view!=MAP_FAILED) munmap(view,size);
  if(fd>=0) close(fd);
 }
#endif
};

GgufFile::GgufFile()=default;
GgufFile::~GgufFile()=default;
GgufFile::GgufFile(GgufFile&&) noexcept=default;
GgufFile& GgufFile::operator=(GgufFile&&) noexcept=default;
namespace {
class Reader {
public:
 explicit Reader(std::span<const std::byte> bytes) : bytes_(bytes) {}
 template<class T> bool read(T& value) {
  static_assert(std::is_trivially_copyable_v<T>);
  if (remaining() < sizeof(T)) return false;
  std::memcpy(&value, bytes_.data()+position_, sizeof(T));
  position_ += sizeof(T);
  if constexpr (std::endian::native == std::endian::big) {
   auto* p=reinterpret_cast<std::byte*>(&value);
   std::reverse(p,p+sizeof(T));
  }
  return true;
 }
 bool read_string(std::string& value) {
  std::uint64_t size{};
  if(!read(size) || size>remaining() || size>64ULL*1024ULL*1024ULL) return false;
  value.assign(reinterpret_cast<const char*>(bytes_.data()+position_),static_cast<std::size_t>(size));
  position_+=static_cast<std::size_t>(size);
  return true;
 }
 bool skip(std::uint64_t n) {
  if(n>remaining()) return false;
  position_+=static_cast<std::size_t>(n); return true;
 }
 [[nodiscard]] std::size_t position() const noexcept { return position_; }
 [[nodiscard]] std::size_t remaining() const noexcept { return bytes_.size()-position_; }
private:
 std::span<const std::byte> bytes_; std::size_t position_{0};
};
bool read_value(Reader& r,GgufValueType type,GgufValue& out) {
 std::uint8_t u8{}; std::int8_t i8{}; std::uint16_t u16{}; std::int16_t i16{};
 std::uint32_t u32{}; std::int32_t i32{}; std::uint64_t u64{}; std::int64_t i64{};
 float f32{}; double f64{}; std::uint8_t b{}; std::string s;
 switch(type) {
  case GgufValueType::uint8: if(!r.read(u8)) return false; out=static_cast<std::uint64_t>(u8); return true;
  case GgufValueType::int8: if(!r.read(i8)) return false; out=static_cast<std::int64_t>(i8); return true;
  case GgufValueType::uint16: if(!r.read(u16)) return false; out=static_cast<std::uint64_t>(u16); return true;
  case GgufValueType::int16: if(!r.read(i16)) return false; out=static_cast<std::int64_t>(i16); return true;
  case GgufValueType::uint32: if(!r.read(u32)) return false; out=static_cast<std::uint64_t>(u32); return true;
  case GgufValueType::int32: if(!r.read(i32)) return false; out=static_cast<std::int64_t>(i32); return true;
  case GgufValueType::uint64: if(!r.read(u64)) return false; out=u64; return true;
  case GgufValueType::int64: if(!r.read(i64)) return false; out=i64; return true;
  case GgufValueType::float32: if(!r.read(f32)) return false; out=static_cast<double>(f32); return true;
  case GgufValueType::float64: if(!r.read(f64)) return false; out=f64; return true;
  case GgufValueType::boolean: if(!r.read(b)||b>1) return false; out=(b!=0); return true;
  case GgufValueType::string: if(!r.read_string(s)) return false; out=std::move(s); return true;
  case GgufValueType::array: return false;
 }
 return false;
}
struct BlockLayout { std::uint32_t elements; std::uint32_t bytes; };
bool block_layout(GgmlType type,BlockLayout& b) {
 switch(type) {
  case GgmlType::f32: b={1,4}; return true;
  case GgmlType::f16: b={1,2}; return true;
  case GgmlType::bf16: b={1,2}; return true;
  case GgmlType::q4_0: b={32,18}; return true;
  case GgmlType::q4_1: b={32,20}; return true;
  case GgmlType::q5_0: b={32,22}; return true;
  case GgmlType::q5_1: b={32,24}; return true;
  case GgmlType::q8_0: b={32,34}; return true;
  case GgmlType::q8_k: b={256,292}; return true;
  case GgmlType::iq3_xxs: b={256,98}; return true;
  case GgmlType::iq3_s: b={256,110}; return true;
  case GgmlType::iq4_nl: b={32,18}; return true;
  case GgmlType::iq4_xs: b={256,140}; return true;
  case GgmlType::tq1_0: b={256,54}; return true;
  case GgmlType::tq2_0: b={256,66}; return true;
  case GgmlType::q2_k: b={256,84}; return true;
  case GgmlType::q3_k: b={256,110}; return true;
  case GgmlType::q4_k: b={256,144}; return true;
  case GgmlType::q5_k: b={256,176}; return true;
  case GgmlType::q6_k: b={256,210}; return true;
 }
 return false;
}
bool tensor_size(const GgufTensorInfo& t,std::uint64_t& bytes) {
 BlockLayout b{}; if(!block_layout(t.type,b)) return false;
 const auto n=t.element_count();
 // Quantization blocks cover the tensor's flattened element stream. A matrix
 // row may begin inside a block, so row boundaries cannot be assumed aligned.
 if(n==0 || t.dimensions.empty() ||
    n%b.elements!=0 || n/b.elements>std::numeric_limits<std::uint64_t>::max()/b.bytes) return false;
 bytes=(n/b.elements)*b.bytes; return true;
}
float half_to_float(std::uint16_t h) {
 const std::uint32_t sign=static_cast<std::uint32_t>(h&0x8000U)<<16U;
 std::uint32_t exp=(h>>10U)&0x1fU, mant=h&0x3ffU, bits{};
 if(exp==0) {
  if(mant==0) bits=sign;
  else { int e=-14; while((mant&0x400U)==0){mant<<=1U;--e;} mant&=0x3ffU; bits=sign|(static_cast<std::uint32_t>(e+127)<<23U)|(mant<<13U); }
 } else if(exp==31) bits=sign|0x7f800000U|(mant<<13U);
 else bits=sign|((exp+112U)<<23U)|(mant<<13U);
 return std::bit_cast<float>(bits);
}
float read_half(const std::byte* p) {
 std::uint16_t h{}; std::memcpy(&h,p,2);
 if constexpr(std::endian::native==std::endian::big) h=static_cast<std::uint16_t>((h>>8U)|(h<<8U));
 return half_to_float(h);
}
float read_bfloat16(const std::byte* p) {
 std::uint16_t h{}; std::memcpy(&h,p,2);
 if constexpr(std::endian::native==std::endian::big) h=static_cast<std::uint16_t>((h>>8U)|(h<<8U));
 const std::uint32_t bits=static_cast<std::uint32_t>(h)<<16U;
 float value{}; std::memcpy(&value,&bits,4); return value;
}
float read_float32(const std::byte* p) {
 std::uint32_t bits{}; std::memcpy(&bits,p,4);
 if constexpr(std::endian::native==std::endian::big)
  bits=((bits&0x000000ffU)<<24U)|((bits&0x0000ff00U)<<8U)|((bits&0x00ff0000U)>>8U)|((bits&0xff000000U)>>24U);
 float value{}; std::memcpy(&value,&bits,4); return value;
}
void decode_quant_block(GgmlType type,const std::byte* b,float* output) {
 constexpr std::size_t block=32;
 const bool q4=type==GgmlType::q4_0||type==GgmlType::q4_1;
 const bool q5=type==GgmlType::q5_0||type==GgmlType::q5_1;
 const bool affine=type==GgmlType::q4_1||type==GgmlType::q5_1;
 const float d=read_half(b),m=affine?read_half(b+2):0.0f;
 if(type==GgmlType::bf16) {
  output[0]=read_bfloat16(b);
 } else if(q4) {
  const auto* qs=b+(affine?4:2);
  for(std::size_t i=0;i<16;++i) {
   const auto packed=std::to_integer<unsigned char>(qs[i]);
   output[i]=d*static_cast<float>(packed&15U)+(affine?m:-8.0f*d);
   output[i+16]=d*static_cast<float>(packed>>4U)+(affine?m:-8.0f*d);
  }
 } else if(q5) {
  const auto* high=b+(affine?4:2);
  const auto* low=high+4;
  for(std::size_t i=0;i<16;++i) {
   const auto mask=static_cast<unsigned char>(1U<<(i%8U));
   const auto packed=std::to_integer<unsigned char>(low[i]);
   const int a=static_cast<int>(packed&15U)+((std::to_integer<unsigned char>(high[i/8])&mask)?16:0);
   const int z=static_cast<int>(packed>>4U)+((std::to_integer<unsigned char>(high[i/8+2])&mask)?16:0);
   output[i]=d*static_cast<float>(a)+(affine?m:-16.0f*d);
   output[i+16]=d*static_cast<float>(z)+(affine?m:-16.0f*d);
  }
 } else if(type==GgmlType::q8_0) {
  for(std::size_t i=0;i<block;++i)
   output[i]=d*static_cast<float>(static_cast<std::int8_t>(std::to_integer<unsigned char>(b[2+i])));
 } else if(type==GgmlType::q8_k) {
  const float scale=read_float32(b);
  for(std::size_t i=0;i<256;++i)
   output[i]=scale*static_cast<float>(static_cast<std::int8_t>(std::to_integer<unsigned char>(b[4+i])));
 } else if(type==GgmlType::iq4_nl) {
  constexpr std::array<std::int8_t,16> values{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
  for(std::size_t i=0;i<16;++i) {
   const auto packed=std::to_integer<unsigned char>(b[2+i]);
   output[i]=d*static_cast<float>(values[packed&15U]);
   output[i+16]=d*static_cast<float>(values[packed>>4U]);
  }
 } else if(type==GgmlType::iq3_xxs) {
  const float d_all=read_half(b);
  const auto* qs=reinterpret_cast<const std::uint8_t*>(b+2);
  const auto* scales_and_signs=qs+64;
  auto load_u32_le=[](const std::byte* p) {
   std::uint32_t value{}; std::memcpy(&value,p,4);
   if constexpr(std::endian::native==std::endian::big)
    value=((value&0x000000ffU)<<24U)|((value&0x0000ff00U)<<8U)|((value&0x00ff0000U)>>8U)|((value&0xff000000U)>>24U);
   return value;
  };
  std::size_t out=0;
  for(unsigned ib32=0;ib32<8;++ib32) {
   const auto aux=load_u32_le(reinterpret_cast<const std::byte*>(scales_and_signs+4U*ib32));
   const float db=d_all*(0.5f+static_cast<float>(aux>>28U))*0.5f;
   for(unsigned l=0;l<4;++l) {
    const auto signs=detail::ksigns_iq2xs[(aux>>(7U*l))&127U];
    const auto grid1=detail::iq3xxs_grid[qs[2U*l]];
    const auto grid2=detail::iq3xxs_grid[qs[2U*l+1U]];
    for(unsigned j=0;j<4;++j) {
     const float sign1=(signs&(1U<<j))?-1.0f:1.0f;
     const float sign2=(signs&(1U<<(j+4U)))?-1.0f:1.0f;
     output[out+j]=db*static_cast<float>((grid1>>(8U*j))&255U)*sign1;
     output[out+j+4U]=db*static_cast<float>((grid2>>(8U*j))&255U)*sign2;
    }
    out+=8;
   }
   qs+=8;
  }
 } else if(type==GgmlType::iq3_s) {
  const float d_all=read_half(b);
  const auto* qs=reinterpret_cast<const std::uint8_t*>(b+2);
  const auto* qh=qs+64;
  const auto* signs=qh+8;
  const auto* scales=signs+32;
  std::size_t out=0;
  for(unsigned ib32=0;ib32<8;ib32+=2) {
   const float db1=d_all*static_cast<float>(1U+2U*(scales[ib32/2U]&15U));
   const float db2=d_all*static_cast<float>(1U+2U*(scales[ib32/2U]>>4U));
   for(unsigned l=0;l<4;++l) {
    const auto index1=static_cast<unsigned>(qs[2U*l])|((static_cast<unsigned>(qh[0])<<(8U-2U*l))&256U);
    const auto index2=static_cast<unsigned>(qs[2U*l+1U])|((static_cast<unsigned>(qh[0])<<(7U-2U*l))&256U);
    const auto grid1=detail::iq3s_grid[index1],grid2=detail::iq3s_grid[index2];
    for(unsigned j=0;j<4;++j) {
     output[out+j]=db1*static_cast<float>((grid1>>(8U*j))&255U)*((signs[l]&(1U<<j))?-1.0f:1.0f);
     output[out+j+4U]=db1*static_cast<float>((grid2>>(8U*j))&255U)*((signs[l]&(1U<<(j+4U)))?-1.0f:1.0f);
    }
    out+=8;
   }
   qs+=8; signs+=4;
   for(unsigned l=0;l<4;++l) {
    const auto index1=static_cast<unsigned>(qs[2U*l])|((static_cast<unsigned>(qh[1])<<(8U-2U*l))&256U);
    const auto index2=static_cast<unsigned>(qs[2U*l+1U])|((static_cast<unsigned>(qh[1])<<(7U-2U*l))&256U);
    const auto grid1=detail::iq3s_grid[index1],grid2=detail::iq3s_grid[index2];
    for(unsigned j=0;j<4;++j) {
     output[out+j]=db2*static_cast<float>((grid1>>(8U*j))&255U)*((signs[l]&(1U<<j))?-1.0f:1.0f);
     output[out+j+4U]=db2*static_cast<float>((grid2>>(8U*j))&255U)*((signs[l]&(1U<<(j+4U)))?-1.0f:1.0f);
    }
    out+=8;
   }
   qh+=2; qs+=8; signs+=4;
  }
 } else if(type==GgmlType::iq4_xs) {
  constexpr std::array<std::int8_t,16> values{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
  const auto scales_h=static_cast<std::uint16_t>(std::to_integer<unsigned char>(b[2])|
   (static_cast<std::uint16_t>(std::to_integer<unsigned char>(b[3]))<<8U));
  const auto* scales_l=reinterpret_cast<const std::uint8_t*>(b+4);
  const auto* qs=reinterpret_cast<const std::uint8_t*>(b+12);
  for(unsigned ib=0;ib<8;++ib) {
   const int scale=((scales_l[ib/2]>>(4U*(ib%2)))&15U)|(((scales_h>>(2U*ib))&3U)<<4U);
   const float dl=d*static_cast<float>(scale-32);
   for(unsigned j=0;j<16;++j) {
    output[ib*32U+j]=dl*static_cast<float>(values[qs[ib*16U+j]&15U]);
    output[ib*32U+j+16U]=dl*static_cast<float>(values[qs[ib*16U+j]>>4U]);
   }
  }
 } else if(type==GgmlType::tq1_0) {
  constexpr std::array<unsigned,6> pow3{1,3,9,27,81,243};
  const auto* qs=reinterpret_cast<const std::uint8_t*>(b);
  const auto* qh=qs+48;
  const float scale=read_half(b+52);
  std::size_t out=0;
  for(unsigned j=0;j<32;j+=32) {
   for(unsigned n=0;n<5;++n) for(unsigned m=0;m<32;++m) {
    const auto q=static_cast<std::uint8_t>(qs[j+m]*pow3[n]);
    const auto xi=(static_cast<unsigned>(q)*3U)>>8U;
    output[out++]=(static_cast<float>(xi)-1.0f)*scale;
   }
  }
  for(unsigned j=32;j<48;j+=16) {
   for(unsigned n=0;n<5;++n) for(unsigned m=0;m<16;++m) {
    const auto q=static_cast<std::uint8_t>(qs[j+m]*pow3[n]);
    const auto xi=(static_cast<unsigned>(q)*3U)>>8U;
    output[out++]=(static_cast<float>(xi)-1.0f)*scale;
   }
  }
  for(unsigned n=0;n<4;++n) for(unsigned j=0;j<4;++j) {
   const auto q=static_cast<std::uint8_t>(qh[j]*pow3[n]);
   const auto xi=(static_cast<unsigned>(q)*3U)>>8U;
   output[out++]=(static_cast<float>(xi)-1.0f)*scale;
  }
 } else if(type==GgmlType::tq2_0) {
  const auto* qs=reinterpret_cast<const std::uint8_t*>(b);
  const float scale=read_half(b+64);
  std::size_t out=0;
  for(unsigned j=0;j<64;j+=32) for(unsigned l=0;l<4;++l) for(unsigned m=0;m<32;++m) {
   const int q=(qs[j+m]>>(l*2U))&3U;
   output[out++]=static_cast<float>(q-1)*scale;
  }
 } else if(type==GgmlType::q2_k) {
  const float d_all=read_half(b+80),min_all=read_half(b+82);
  const auto* scales=reinterpret_cast<const std::uint8_t*>(b);
  const auto* q=reinterpret_cast<const std::uint8_t*>(b+16);
  std::size_t out=0,scale_index=0;
  for(std::size_t n=0;n<256;n+=128) {
   unsigned shift=0;
   for(unsigned j=0;j<4;++j) {
    auto scale=scales[scale_index++];
    float dl=d_all*static_cast<float>(scale&0x0fU);
    float ml=min_all*static_cast<float>(scale>>4U);
    for(unsigned l=0;l<16;++l) output[out++]=dl*static_cast<float>((q[l]>>shift)&3U)-ml;
    scale=scales[scale_index++];
    dl=d_all*static_cast<float>(scale&0x0fU);
    ml=min_all*static_cast<float>(scale>>4U);
    for(unsigned l=0;l<16;++l) output[out++]=dl*static_cast<float>((q[l+16]>>shift)&3U)-ml;
    shift+=2;
   }
   q+=32;
  }
 } else if(type==GgmlType::q3_k) {
  const auto* hmask=reinterpret_cast<const std::uint8_t*>(b);
  const auto* q=reinterpret_cast<const std::uint8_t*>(b+32);
  const auto* scale_bytes=b+96;
  const float d_all=read_half(b+108);
  auto load_u32_le=[](const std::byte* p) {
   std::uint32_t value{}; std::memcpy(&value,p,4);
   if constexpr(std::endian::native==std::endian::big)
    value=((value&0x000000ffU)<<24U)|((value&0x0000ff00U)<<8U)|((value&0x00ff0000U)>>8U)|((value&0xff000000U)>>24U);
   return value;
  };
  std::uint32_t aux[4]{load_u32_le(scale_bytes),load_u32_le(scale_bytes+4),load_u32_le(scale_bytes+8),0};
  constexpr std::uint32_t kmask1=0x03030303U,kmask2=0x0f0f0f0fU;
  const auto tmp=aux[2];
  aux[2]=((aux[0]>>4U)&kmask2)|(((tmp>>4U)&kmask1)<<4U);
  aux[3]=((aux[1]>>4U)&kmask2)|(((tmp>>6U)&kmask1)<<4U);
  aux[0]=(aux[0]&kmask2)|(((tmp>>0U)&kmask1)<<4U);
  aux[1]=(aux[1]&kmask2)|(((tmp>>2U)&kmask1)<<4U);
  const auto* scales=reinterpret_cast<const std::int8_t*>(aux);
  std::size_t out=0; int scale_index=0; std::uint8_t mask=1;
  for(std::size_t n=0;n<256;n+=128) {
   unsigned shift=0;
   for(unsigned j=0;j<4;++j) {
    float dl=d_all*static_cast<float>(scales[scale_index++]-32);
    for(unsigned l=0;l<16;++l)
     output[out++]=dl*static_cast<float>(static_cast<int>((q[l]>>shift)&3U)-((hmask[l]&mask)?0:4));
    dl=d_all*static_cast<float>(scales[scale_index++]-32);
    for(unsigned l=0;l<16;++l)
     output[out++]=dl*static_cast<float>(static_cast<int>((q[l+16]>>shift)&3U)-((hmask[l+16]&mask)?0:4));
    shift+=2; mask=static_cast<std::uint8_t>(mask<<1U);
   }
   q+=32;
  }
 } else if(type==GgmlType::q4_k||type==GgmlType::q5_k) {
  const float d_all=read_half(b),min_all=read_half(b+2);
  const auto* scales=reinterpret_cast<const std::uint8_t*>(b+4);
  const auto get_scale_min=[](unsigned j,const std::uint8_t* packed,std::uint8_t& scale,std::uint8_t& minimum) {
   if(j<4) { scale=packed[j]&63U; minimum=packed[j+4]&63U; }
   else {
    scale=static_cast<std::uint8_t>((packed[j+4]&15U)|((packed[j-4]>>6U)<<4U));
    minimum=static_cast<std::uint8_t>((packed[j+4]>>4U)|((packed[j]>>6U)<<4U));
   }
  };
  const auto* q=reinterpret_cast<const std::uint8_t*>(b+(type==GgmlType::q4_k?16:48));
  const auto* high=type==GgmlType::q5_k?reinterpret_cast<const std::uint8_t*>(b+16):nullptr;
  std::uint8_t mask1=1,mask2=2; unsigned scale_index=0;
  for(unsigned j=0;j<4;++j) {
   std::uint8_t s1{},m1{},s2{},m2{};
   get_scale_min(scale_index++,scales,s1,m1);
   get_scale_min(scale_index++,scales,s2,m2);
   const float d1=d_all*s1,min1=min_all*m1,d2=d_all*s2,min2=min_all*m2;
   for(unsigned l=0;l<32;++l) {
    unsigned q1=q[l]&15U,q2=q[l]>>4U;
    if(high) {
     if(high[l]&mask1) q1+=16U;
     if(high[l]&mask2) q2+=16U;
    }
    output[j*64U+l]=d1*static_cast<float>(q1)-min1;
    output[j*64U+l+32U]=d2*static_cast<float>(q2)-min2;
   }
   q+=32;
   if(high) { mask1=static_cast<std::uint8_t>(mask1<<2U); mask2=static_cast<std::uint8_t>(mask2<<2U); }
  }
 } else if(type==GgmlType::q6_k) {
  const auto* ql=reinterpret_cast<const std::uint8_t*>(b);
  const auto* qh=reinterpret_cast<const std::uint8_t*>(b+128);
  const auto* scales=reinterpret_cast<const std::int8_t*>(b+192);
  const float d_all=read_half(b+208);
  for(unsigned n=0;n<2;++n) {
   for(unsigned l=0;l<32;++l) {
    const int q1=static_cast<int>(ql[l]&15U)|static_cast<int>((qh[l]&3U)<<4U);
    const int q2=static_cast<int>(ql[l+32]&15U)|static_cast<int>(((qh[l]>>2U)&3U)<<4U);
    const int q3=static_cast<int>(ql[l]>>4U)|static_cast<int>(((qh[l]>>4U)&3U)<<4U);
    const int q4=static_cast<int>(ql[l+32]>>4U)|static_cast<int>(((qh[l]>>6U)&3U)<<4U);
    const unsigned group=l/16U,base=n*8U;
    output[n*128U+l]=d_all*scales[base+group]*(q1-32);
    output[n*128U+l+32U]=d_all*scales[base+2U+group]*(q2-32);
    output[n*128U+l+64U]=d_all*scales[base+4U+group]*(q3-32);
    output[n*128U+l+96U]=d_all*scales[base+6U+group]*(q4-32);
   }
   ql+=64; qh+=32;
  }
 }
}
}
std::uint64_t GgufTensorInfo::element_count() const noexcept {
 std::uint64_t count=1;
 for(auto d:dimensions) { if(d==0 || count>std::numeric_limits<std::uint64_t>::max()/d) return 0; count*=d; }
 return count;
}
Result<GgufFile> GgufFile::open(const std::filesystem::path& path) {
 try {
  GgufFile model;
  model.mapping_=std::make_unique<Mapping>();
#if defined(_WIN32)
  model.mapping_->file=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
  if(model.mapping_->file==INVALID_HANDLE_VALUE)
   return Result<GgufFile>::failure("gguf_open_failed","Cannot open model file: "+path.string());
  LARGE_INTEGER file_size{};
  if(!GetFileSizeEx(model.mapping_->file,&file_size)||file_size.QuadPart<=0||
     static_cast<unsigned long long>(file_size.QuadPart)>std::numeric_limits<std::size_t>::max())
   return Result<GgufFile>::failure("gguf_file_size","Invalid or unsupported model file size");
  model.mapping_->mapping=CreateFileMappingW(model.mapping_->file,nullptr,PAGE_READONLY,0,0,nullptr);
  if(!model.mapping_->mapping)
   return Result<GgufFile>::failure("gguf_map_failed","Unable to create read-only model mapping");
  model.mapping_->view=MapViewOfFile(model.mapping_->mapping,FILE_MAP_READ,0,0,0);
  if(!model.mapping_->view)
   return Result<GgufFile>::failure("gguf_map_failed","Unable to map model file into memory");
  model.file_data_=std::span<const std::byte>(
   static_cast<const std::byte*>(model.mapping_->view),static_cast<std::size_t>(file_size.QuadPart));
#else
  model.mapping_->fd=::open(path.c_str(),O_RDONLY);
  if(model.mapping_->fd<0)
   return Result<GgufFile>::failure("gguf_open_failed","Cannot open model file: "+path.string());
  struct stat file_stat{};
  if(fstat(model.mapping_->fd,&file_stat)!=0||file_stat.st_size<=0||
     static_cast<std::uintmax_t>(file_stat.st_size)>std::numeric_limits<std::size_t>::max())
   return Result<GgufFile>::failure("gguf_file_size","Invalid or unsupported model file size");
  model.mapping_->size=static_cast<std::size_t>(file_stat.st_size);
  model.mapping_->view=mmap(nullptr,model.mapping_->size,PROT_READ,MAP_PRIVATE,model.mapping_->fd,0);
  if(model.mapping_->view==MAP_FAILED)
   return Result<GgufFile>::failure("gguf_map_failed","Unable to map model file into memory");
  model.file_data_=std::span<const std::byte>(
   static_cast<const std::byte*>(model.mapping_->view),model.mapping_->size);
#endif
  Reader r(model.file_data_);
  std::uint32_t magic{},version{}; std::uint64_t tensor_count{},metadata_count{};
  if(!r.read(magic)||magic!=0x46554747U) return Result<GgufFile>::failure("gguf_magic","File does not have GGUF magic");
  if(!r.read(version)||(version!=2&&version!=3)) return Result<GgufFile>::failure("gguf_version","Only GGUF versions 2 and 3 are supported");
  if(!r.read(tensor_count)||!r.read(metadata_count)||tensor_count>1000000||metadata_count>1000000)
   return Result<GgufFile>::failure("gguf_header","Invalid GGUF header counts");
  model.version_=version;
  for(std::uint64_t i=0;i<metadata_count;++i) {
   std::string key; std::uint32_t raw_type{};
   if(!r.read_string(key)||!r.read(raw_type)||raw_type>12)
    return Result<GgufFile>::failure("gguf_metadata","Malformed GGUF metadata entry");
   const auto type=static_cast<GgufValueType>(raw_type);
   if(type==GgufValueType::array) {
    std::uint32_t element_type{}; std::uint64_t count{};
    if(!r.read(element_type)||element_type>12||!r.read(count)||count>100000000ULL)
     return Result<GgufFile>::failure("gguf_metadata","Malformed GGUF metadata array header");
    std::vector<GgufValue> values; values.reserve(static_cast<std::size_t>(count));
    for(std::uint64_t n=0;n<count;++n) {
     GgufValue item;
     if(!read_value(r,static_cast<GgufValueType>(element_type),item))
      return Result<GgufFile>::failure("gguf_metadata","Malformed GGUF metadata array value");
     values.push_back(std::move(item));
    }
    model.arrays_.insert_or_assign(std::move(key),std::move(values));
    continue;
   }
   GgufValue value;
   if(!read_value(r,type,value)) return Result<GgufFile>::failure("gguf_metadata","Malformed GGUF metadata value");
   model.metadata_.insert_or_assign(std::move(key),std::move(value));
  }
  if(const auto it=model.metadata_.find("general.alignment");it!=model.metadata_.end()) {
   if(const auto* value=std::get_if<std::uint64_t>(&it->second)) model.alignment_=*value;
  }
  if(model.alignment_==0 || (model.alignment_&(model.alignment_-1))!=0 || model.alignment_>4096)
   return Result<GgufFile>::failure("gguf_alignment","Invalid GGUF tensor alignment");
  for(std::uint64_t i=0;i<tensor_count;++i) {
   GgufTensorInfo t; std::uint32_t dimensions{},type{};
   if(!r.read_string(t.name)||!r.read(dimensions)||dimensions==0||dimensions>4)
    return Result<GgufFile>::failure("gguf_tensor","Malformed tensor descriptor");
   t.dimensions.resize(dimensions);
   for(auto& d:t.dimensions) if(!r.read(d)||d==0) return Result<GgufFile>::failure("gguf_tensor","Invalid tensor dimensions");
   if(!r.read(type)) return Result<GgufFile>::failure("gguf_tensor","Missing tensor type");
   t.type=static_cast<GgmlType>(type);
   if(!r.read(t.offset)||!tensor_size(t,t.byte_size))
    return Result<GgufFile>::failure("gguf_tensor_type","Unsupported tensor type or invalid block dimensions: "+t.name);
   if(!model.tensors_.emplace(t.name,std::move(t)).second)
    return Result<GgufFile>::failure("gguf_duplicate_tensor","Duplicate tensor name");
  }
  const auto aligned=(r.position()+model.alignment_-1)&~(model.alignment_-1);
  if(aligned>model.file_data_.size()) return Result<GgufFile>::failure("gguf_data_offset","Tensor data offset exceeds file size");
  model.data_offset_=aligned;
  for(const auto& [name,t]:model.tensors_) {
   if(t.offset>model.file_data_.size()-model.data_offset_ || t.byte_size>model.file_data_.size()-model.data_offset_-t.offset)
    return Result<GgufFile>::failure("gguf_tensor_bounds","Tensor data exceeds file bounds: "+name);
  }
  return Result<GgufFile>::success(std::move(model));
 } catch(const std::exception& e) {
  return Result<GgufFile>::failure("gguf_exception",e.what());
 }
}
const std::vector<GgufValue>* GgufFile::array(const std::string& key) const noexcept { const auto it=arrays_.find(key); return it==arrays_.end()?nullptr:&it->second; }
const GgufTensorInfo* GgufFile::tensor(const std::string& name) const noexcept {
 const auto it=tensors_.find(name); return it==tensors_.end()?nullptr:&it->second;
}
Result<std::span<const std::byte>> GgufFile::tensor_data(const std::string& name) const {
 const auto* info=tensor(name);
 if(!info) return Result<std::span<const std::byte>>::failure("tensor_not_found","Tensor not found: "+name);
 const auto begin=static_cast<std::size_t>(data_offset_+info->offset);
 return Result<std::span<const std::byte>>::success(file_data_.subspan(begin,static_cast<std::size_t>(info->byte_size)));
}
Result<std::vector<std::byte>> GgufFile::tensor_bytes(const std::string& name) const {
 auto view=tensor_data(name);
 if(!view) return Result<std::vector<std::byte>>::failure(view.error().code,view.error().message);
 return Result<std::vector<std::byte>>::success(
  std::vector<std::byte>(view.value().begin(),view.value().end()));
}
Result<std::vector<float>> GgufFile::tensor_row(const std::string& name,std::size_t row) const {
 const auto* info=tensor(name);
 if(!info||info->dimensions.size()!=2||row>=info->dimensions[1])
  return Result<std::vector<float>>::failure("tensor_row_invalid","Tensor row is outside a two-dimensional tensor");
 auto raw=tensor_data(name);
 if(!raw) return Result<std::vector<float>>::failure(raw.error().code,raw.error().message);
 const auto columns=static_cast<std::size_t>(info->dimensions[0]);
 const auto start=row*columns,end=start+columns;
 std::vector<float> output(columns);
 if(info->type==GgmlType::f32) {
  std::memcpy(output.data(),raw.value().data()+start*sizeof(float),columns*sizeof(float));
 } else if(info->type==GgmlType::f16||info->type==GgmlType::bf16) {
  const auto* p=raw.value().data()+start*2;
  for(std::size_t i=0;i<columns;++i) output[i]=info->type==GgmlType::f16?read_half(p+i*2):read_bfloat16(p+i*2);
 } else {
  BlockLayout layout{};
  if(!block_layout(info->type,layout))
   return Result<std::vector<float>>::failure("tensor_type_unsupported","Unsupported tensor type for row decoding");
  std::array<float,256> decoded{};
  const auto first_block=(start/layout.elements)*layout.elements;
  for(std::size_t base=first_block;base<end;base+=layout.elements) {
   decode_quant_block(info->type,raw.value().data()+(base/layout.elements)*layout.bytes,decoded.data());
   for(std::size_t i=0;i<layout.elements;++i) {
    const auto flat=base+i;
    if(flat>=start&&flat<end) output[flat-start]=decoded[i];
   }
  }
 }
 return Result<std::vector<float>>::success(std::move(output));
}
Result<std::vector<float>> GgufFile::tensor_matvec(const std::string& name,std::span<const float> input,std::size_t thread_count) const {
 const auto* info=tensor(name);
 if(!info||info->dimensions.size()!=2||input.size()!=info->dimensions[0])
  return Result<std::vector<float>>::failure("tensor_matvec_shape","Matrix dimensions do not match the input vector");
 auto raw=tensor_data(name);
 if(!raw) return Result<std::vector<float>>::failure(raw.error().code,raw.error().message);
 const auto columns=static_cast<std::size_t>(info->dimensions[0]);
 const auto rows=static_cast<std::size_t>(info->dimensions[1]);
 std::vector<float> output(rows,0.0f);
 BlockLayout layout{};
 const bool floating=info->type==GgmlType::f32||info->type==GgmlType::f16||info->type==GgmlType::bf16;
 if(!floating&&!block_layout(info->type,layout))
  return Result<std::vector<float>>::failure("tensor_type_unsupported","Unsupported tensor type for matrix-vector operation");
 const auto worker=[&](std::size_t first_row,std::size_t last_row) {
  std::array<float,256> decoded{};
  for(std::size_t row=first_row;row<last_row;++row) {
   double sum=0.0;
   const auto start=row*columns,end=start+columns;
   if(floating) {
    const auto row_bytes=columns*(info->type==GgmlType::f32?4U:2U);
    const auto* p=raw.value().data()+row*row_bytes;
    for(std::size_t col=0;col<columns;++col) {
     float weight{};
     if(info->type==GgmlType::f32) std::memcpy(&weight,p+col*4,4);
     else weight=info->type==GgmlType::f16?read_half(p+col*2):read_bfloat16(p+col*2);
     sum+=static_cast<double>(weight)*input[col];
    }
   } else {
    const auto first_block=(start/layout.elements)*layout.elements;
    for(std::size_t base=first_block;base<end;base+=layout.elements) {
     decode_quant_block(info->type,raw.value().data()+(base/layout.elements)*layout.bytes,decoded.data());
     for(std::size_t i=0;i<layout.elements;++i) {
      const auto flat=base+i;
      if(flat>=start&&flat<end) sum+=static_cast<double>(decoded[i])*input[flat-start];
     }
    }
   }
   output[row]=static_cast<float>(sum);
  }
 };
 if(thread_count==0) {
  const auto hardware=std::thread::hardware_concurrency();
  thread_count=hardware==0?1:hardware;
 }
 const auto workers=std::min<std::size_t>({thread_count,rows,8});
 if(workers<=1) worker(0,rows);
     else {
      std::vector<std::thread> threads;
      threads.reserve(workers);
      try {
       for(std::size_t index=0;index<workers;++index) {
        const auto first=rows*index/workers;
        const auto last=rows*(index+1)/workers;
        threads.emplace_back(worker,first,last);
       }
      } catch(const std::exception& error) {
       for(auto& thread:threads) if(thread.joinable()) thread.join();
       return Result<std::vector<float>>::failure("tensor_thread_start_failed",error.what());
      }
      for(auto& thread:threads) thread.join();
     }
 return Result<std::vector<float>>::success(std::move(output));
}
Result<std::vector<float>> GgufFile::tensor_f32(const std::string& name) const {
 const auto* info=tensor(name);
 if(!info) return Result<std::vector<float>>::failure("tensor_not_found","Tensor not found: "+name);
 auto raw=tensor_data(name); if(!raw) return Result<std::vector<float>>::failure(raw.error().code,raw.error().message);
 const auto bytes=raw.value(); const auto count=static_cast<std::size_t>(info->element_count());
 std::vector<float> output(count);
 const auto* p=bytes.data();
 switch(info->type) {
  case GgmlType::f32:
   std::memcpy(output.data(),p,count*sizeof(float)); break;
  case GgmlType::f16:
   for(std::size_t i=0;i<count;++i) { output[i]=read_half(p+i*2); }
   break;
  case GgmlType::bf16:
   for(std::size_t i=0;i<count;++i) { output[i]=read_bfloat16(p+i*2); }
   break;
  case GgmlType::q4_0:
  case GgmlType::q4_1:
  case GgmlType::q5_0:
  case GgmlType::q5_1:
  case GgmlType::q8_0:
  case GgmlType::q8_k:
  case GgmlType::iq3_xxs:
  case GgmlType::iq3_s:
  case GgmlType::iq4_nl:
  case GgmlType::iq4_xs:
  case GgmlType::tq1_0:
  case GgmlType::tq2_0:
  case GgmlType::q2_k:
  case GgmlType::q3_k:
  case GgmlType::q4_k:
  case GgmlType::q5_k:
  case GgmlType::q6_k: {
   BlockLayout layout{};
   if(!block_layout(info->type,layout))
    return Result<std::vector<float>>::failure("tensor_type_unsupported","Unsupported tensor type for FP32 decoding");
   for(std::size_t base=0;base<count;base+=layout.elements)
    decode_quant_block(info->type,p+(base/layout.elements)*layout.bytes,output.data()+base);
   break;
  }
 }
 return Result<std::vector<float>>::success(std::move(output));
}
} // namespace blud::inference
