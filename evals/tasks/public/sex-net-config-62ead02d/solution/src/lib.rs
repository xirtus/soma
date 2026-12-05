#![no_std]
// SPDX-License-Identifier: GPL-3.0-only
//! Bounded immutable BOOT network configuration data, never a capability.
//! Reading or copying these words grants no route, device, memory or endpoint
//! authority. sex-pdx must attest the held BOOT grant independently. A validated
//! on-link gateway can carry configured unicast endpoints outside the local link.

pub const SYS_CONFIG:u64=71;
pub const HOST_NAME:&[u8]=b"probe.sexos.test";
pub const DNS_NAME:&[u8]=b"\x05probe\x05sexos\x04test\0";
pub const DNS_QUESTION:&[u8]=b"\x05probe\x05sexos\x04test\0\0\x01\0\x01";
pub const MAX_TICKET:u32=17_535;
/// Protocol endpoint sanctioned by BOOT profile1. This data cannot authorize a
/// connection; the held network route, exact subject and trust grant must join.
pub const TLS_PORT:u16=46080;
const VERSION:u8=1;
const SOURCE_BASE:u16=48_000;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Config {
 pub local:[u8;4],pub prefix:u8,pub gateway:[u8;4],pub dns:[u8;4],
 pub dns_port:u16,pub http:[u8;4],pub http_port:u16,pub listen_port:u16,
 pub source_base:u16,pub profile:u8,
}

fn mask(prefix:u8)->Option<u32> {
 if (1..=30).contains(&prefix) {Some(u32::MAX<<(32-prefix))}else{None}
}
fn usable(address:[u8;4],mask:u32)->bool {
 if address[0]==0||address[0]==127||address[0]>=224 {return false;}
 let host=u32::from_be_bytes(address)&!mask;
 host!=0&&host!=!mask
}
fn unicast(address:[u8;4])->bool {address[0]!=0&&address[0]!=127&&address[0]<224}

impl Config {
 pub const CONTROLLED:Self=Self {
  local:[10,0,2,15],prefix:24,gateway:[10,0,2,2],dns:[10,0,2,2],dns_port:46079,
  http:[10,0,2,2],http_port:46078,listen_port:46076,source_base:SOURCE_BASE,profile:1,
 };

 /// Membership is restricted to usable unicast hosts on the configured local
 /// subnet. Invalid prefixes/local hosts fail closed even for constructed data.
 pub fn contains(&self,address:[u8;4])->bool {
  let Some(mask)=mask(self.prefix)else{return false;};
  usable(self.local,mask)&&usable(address,mask)
   &&u32::from_be_bytes(self.local)&mask==u32::from_be_bytes(address)&mask
 }

 /// Validation is required even when public fields were constructed directly.
 /// Endpoints may be off-link; the gateway must remain a usable local neighbor.
 /// Endpoint selection is immutable BOOT data, never newly granted authority.
 pub fn valid(&self)->bool {
  self.profile==1&&self.contains(self.local)&&self.contains(self.gateway)
   &&self.endpoint(self.dns)&&self.endpoint(self.http)&&self.gateway!=self.local
   &&self.dns_port!=0&&self.http_port!=0&&self.listen_port!=0
   &&self.listen_port<self.source_base&&self.source_base==SOURCE_BASE
   &&u32::from(self.source_base)+MAX_TICKET==u32::from(u16::MAX)
 }

 fn endpoint(&self,address:[u8;4])->bool {
  let Some(mask)=mask(self.prefix)else{return false;};
  unicast(address)&&address!=self.local
   &&(u32::from_be_bytes(address)&mask!=u32::from_be_bytes(self.local)&mask||self.contains(address))
 }

 /// Known protocol profile data only; no arbitrary name, pointer or ownership.
 pub fn hostname(&self)->Option<&'static[u8]> {
  if self.profile==1 {Some(HOST_NAME)}else{None}
 }

 /// Profile1's TLS peer shares its sanctioned named address, with a distinct
 /// fixed protocol port. No caller-supplied port/address is accepted.
 pub fn tls_endpoint(&self)->Option<([u8;4],u16)> {
  self.valid().then_some((self.http,TLS_PORT))
 }

 /// Canonical scalar representation. This encoder does not sanction its input;
 /// consumers still validate constructed data or use the checked decoder.
 pub fn to_words(&self)->[u64;4] {
  [u64::from(u32::from_be_bytes(self.local))|(u64::from(self.prefix)<<32)
    |(u64::from(self.profile)<<40)|(u64::from(VERSION)<<56),
   u64::from(u32::from_be_bytes(self.gateway))|(u64::from(u32::from_be_bytes(self.dns))<<32),
   u64::from(self.dns_port)|(u64::from(self.http_port)<<16)
    |(u64::from(self.listen_port)<<32)|(u64::from(self.source_base)<<48),
   u64::from(u32::from_be_bytes(self.http))]
 }

 pub fn from_words(words:[u64;4])->Option<Self> {
  if words[0]>>56!=u64::from(VERSION)||(words[0]>>48)&255!=0||words[3]>>32!=0 {return None;}
  let value=Self {
   local:(words[0]as u32).to_be_bytes(),prefix:(words[0]>>32)as u8,
   profile:(words[0]>>40)as u8,gateway:(words[1]as u32).to_be_bytes(),
   dns:((words[1]>>32)as u32).to_be_bytes(),dns_port:words[2]as u16,
   http_port:(words[2]>>16)as u16,listen_port:(words[2]>>32)as u16,
   source_base:(words[2]>>48)as u16,http:(words[3]as u32).to_be_bytes(),
  };
  if value.valid() {Some(value)}else{None}
 }
}
