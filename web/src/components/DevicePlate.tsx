const shade = "#bfd5fa";
const light = "#e1ecff";
const ink = "#2457ad";

function Pump() {
  return <g transform="translate(64 8)">
    <path d="M34 19V9Q34 1 43 2L74 6Q80 7 80 15V24H74V14L40 9V21Z"/>
    <path fill={shade} d="M18 25L43 15L94 21Q99 22 99 28V115L75 129Z"/>
    <path fill={light} d="M18 25L43 15L94 21L72 32Z"/>
    <path d="M80 34L96 27M80 37V119M83 88L96 81M83 92L96 85M83 96L96 89M83 100L96 93M83 104L96 97"/>
    <g transform="matrix(1 .125 0 1 16 24)">
      <rect width="60" height="98" rx="6"/>
      <rect x="4" y="5" width="52" height="53" rx="4" fill={light}/>
      <rect x="9" y="10" width="42" height="23" rx="2" fill={ink}/>
      <path stroke="white" d="M13 15H27M13 19H21M13 27H30M35 16V26H39V16ZM43 16V26H47V16Z"/>
      {Array.from({length:15},(_,i)=><rect key={i} x={9+i%5*9} y={37+Math.floor(i/5)*6} width="6" height="3.5" rx="1"/>)}
      <rect x="4" y="63" width="52" height="29" rx="3" fill={light}/>
      <rect x="10" y="69" width="40" height="15" rx="2"/>
      <path d="M14 74H46M14 77H46M0 61H60M31 87H40"/>
      <rect x="0" y="71" width="5" height="12" rx="1" fill={shade}/>
    </g>
    <path fill="none" d="M16 99C-10 97 -6 55 4 42S9 14 -2 8M76 107C116 108 94 134 119 133"/>
    <rect x="0" y="36" width="8" height="16" rx="3" transform="rotate(19 4 44)"/>
  </g>
}

function Ventilator() {
  return <g transform="translate(55 5)">
    <path fill={shade} d="M53 93H65V123H53Z"/>
    <path d="M24 123L55 115L87 121L96 127L63 124L40 135L30 133L48 123L22 128Z"/>
    {[25,37,90].map((x,i)=><circle key={x} cx={x} cy={i===1?136:130} r="4" fill={ink}/>)}
    <path fill={light} d="M20 57L52 48L104 55V89L74 104L20 96Z"/>
    <path fill={shade} d="M74 69L104 55V89L74 104Z"/>
    <path d="M20 57L74 69V104L20 96Z"/>
    <path d="M23 62L71 72V83L23 75ZM80 74L99 65M80 78L99 69M80 82L99 73M80 86L99 77M80 90L99 81"/>
    <path fill={shade} d="M25 8L37 4L101 12V61L90 66Z"/>
    <g transform="matrix(1 .13 0 1 23 7)">
      <rect width="69" height="51" rx="4"/>
      <rect x="4" y="4" width="60" height="37" rx="2" fill={ink}/>
      {[12,22,32].map(y=><path key={y} transform={`translate(8 ${y})`} d="M0 2H5L8 -4L10 4L12 0H20L23 -4L26 3L28 0H38M43 -2H51M43 1H48" stroke="white" fill="none"/>)}
      <circle cx="60" cy="46" r="3" fill={shade}/><path d="M6 46H15M18 46H23"/>
    </g>
    {[31,46,62].map((x,i)=><circle key={x} cx={x} cy={85+i*3} r="5" fill={shade}/>)}
    <path d="M30 85C-2 84 27 131 1 128S-13 44 23 46" fill="none" strokeWidth="7"/>
    <path d="M30 85C-2 84 27 131 1 128S-13 44 23 46" fill="none" stroke={light} strokeDasharray="2 1" strokeWidth="5"/>
  </g>
}

function Imaging() {
  return <g transform="translate(14 5)">
    <path fill={shade} d="M36 120L77 109L111 119V128L75 141L36 131Z"/>
    <path d="M36 120L77 109L111 119L75 131Z"/>
    <path fill={light} d="M50 116V64L67 54L87 63V116L69 124Z"/>
    <path fill={shade} d="M69 124V74L87 63V116Z"/>
    <path d="M113 108C22 132 27 -1 112 16L128 10C27 -17 5 128 99 121L119 114Z" fill={shade}/>
    <path d="M128 10C36 -13 18 129 119 114L119 103C38 117 54 6 126 21Z" fill={light}/>
    <path d="M103 10L127 5L143 12V33L121 40L103 31Z"/>
    <path fill={shade} d="M121 40V19L143 12V33Z"/>
    <path d="M103 10L121 19M108 23L116 27M108 26L116 30"/>
    <path d="M104 95L126 88L142 94V108L122 116L104 109Z"/>
    <path fill={shade} d="M122 116V102L142 94V108Z"/>
    <ellipse cx="123" cy="94" rx="14" ry="5"/>
    <path fill={light} d="M151 126L173 119L206 128L183 138Z"/>
    <path d="M160 88V123L180 129L196 123V91Z"/>
    <path fill={shade} d="M180 129V97L196 91V123Z"/>
    <path d="M87 69L109 63L217 88V94L196 101L87 75Z"/>
    <path fill={light} d="M87 69L109 63L217 88L196 95Z"/>
    <path d="M196 101V95M163 99L177 103M163 103L177 107M163 107L177 111"/>
    <ellipse cx="59" cy="69" rx="13" ry="15"/><ellipse cx="59" cy="69" rx="8" ry="10" fill={shade}/>
  </g>
}

export function DevicePlate({code}: {code: string}) {
  return <svg viewBox="0 0 240 155" aria-hidden="true" fill="white" stroke={ink} strokeWidth="1.25" strokeLinejoin="round" strokeLinecap="round">
    {code === "FRN" ? <Pump/> : code === "CBK" ? <Ventilator/> : <Imaging/>}
  </svg>
}
